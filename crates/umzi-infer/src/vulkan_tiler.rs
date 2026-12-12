//! Page tiling on Vulkan. The shared [`PageWalk`] is played into a list of steps,
//! which one command buffer per page records: upload the 8-bit page, then per batch
//! extract tiles into the model input, run the model's recorded commands, and copy
//! or blend its output; normalize the page, then download it. One submit per page.

use umzi_common::tiling::TileGroup;
use umzi_vulkan::ash::vk;
use umzi_vulkan::{Buffer, Check, Context, shaders};

use crate::error::{InferError, Result, narrow, vk_err};
use crate::tiling::{BlendRegion, PagePlan, PageWalk, TileGrid, TileOps};

const EXTRACT: usize = 0;
const COPY: usize = 1;
const BLEND: usize = 2;
const FINISH: usize = 3;
const FINISH_STRIP: usize = 4;
const MODES: usize = 5;

const GRID_INTS: usize = 27;
const _: () = assert!(size_of::<TileGrid>() == GRID_INTS * 4);
/// Ints per dispatch record in `tiling.comp`: the grid, then the step's arguments.
const RECORD_INTS: usize = GRID_INTS + 13;
/// `tiling.comp` args: the 256-entry /255 table, then 8 header ints, then records.
const HEADER_INTS: usize = 256 + 8;
const WORKGROUP: usize = 256;

/// The model's recorded batch: a secondary command buffer that reads planar FP32
/// input at `input_offset` of `arena` and writes planar FP32 output at `output_offset`.
pub(crate) struct ModelBatch {
    pub command: vk::CommandBuffer,
    pub arena: vk::Buffer,
    pub arena_bytes: u64,
    pub input_offset: u64,
    pub output_offset: u64,
}

enum Step {
    Dispatch {
        mode: usize,
        groups: [u32; 2],
        record: u32,
    },
    Model,
}

/// [`TileOps`] that lists the page's steps and writes their dispatch records.
struct Steps {
    args: Vec<i32>,
    steps: Vec<Step>,
    pixels: usize,
}

impl Steps {
    fn dispatch(
        &mut self,
        mode: usize,
        grid: &TileGrid,
        extra: &[i32],
        work: [usize; 2],
    ) -> Result<()> {
        let record = narrow(
            (self.args.len() - HEADER_INTS) / RECORD_INTS,
            "Vulkan tiling records",
        )?;
        // SAFETY: TileGrid is repr(C) with GRID_INTS i32 fields (asserted above).
        let ints = unsafe {
            std::slice::from_raw_parts((grid as *const TileGrid).cast::<i32>(), GRID_INTS)
        };
        self.args.extend_from_slice(ints);
        self.args.extend_from_slice(extra);
        self.args
            .resize(HEADER_INTS + (record as usize + 1) * RECORD_INTS, 0);
        // Grid-stride loops in the shader cover work past the guaranteed 65535 groups.
        let x = work[0].div_ceil(WORKGROUP).clamp(1, 65535) as u32;
        let y = work[1].clamp(1, 65535) as u32;
        self.steps.push(Step::Dispatch {
            mode,
            groups: [x, y],
            record,
        });
        Ok(())
    }
}

impl TileOps for Steps {
    fn extract(
        &mut self,
        grid: &TileGrid,
        first_column: i32,
        first_row: i32,
        real: i32,
    ) -> Result<()> {
        let work = [grid.input_plane()?, grid.batch as usize];
        self.dispatch(EXTRACT, grid, &[first_column, first_row, real], work)
    }

    fn begin_group(&mut self, base: bool, _: &TileGroup) -> Result<()> {
        if base {
            Ok(())
        } else {
            Err(InferError::Unimplemented(
                "several tile shapes on the Vulkan page tiler",
            ))
        }
    }

    fn model(&mut self, _: &TileGroup) -> Result<()> {
        self.steps.push(Step::Model);
        Ok(())
    }

    fn copy(
        &mut self,
        grid: &TileGrid,
        first_column: i32,
        first_row: i32,
        real: i32,
    ) -> Result<()> {
        let work = [grid.output_plane()?, real as usize];
        self.dispatch(COPY, grid, &[first_column, first_row, real], work)
    }

    fn blend(&mut self, grid: &TileGrid, region: BlendRegion) -> Result<()> {
        let first: i32 = narrow(region.first, "Vulkan tiling tile index")?;
        let extra = [
            first,
            region.real,
            region.left,
            region.top,
            region.width,
            region.height,
        ];
        let work = [region.width as usize, region.height as usize];
        self.dispatch(BLEND, grid, &extra, work)
    }

    fn finish_strip(&mut self, grid: &TileGrid, y_start: i32, rows: i32) -> Result<()> {
        let work = [(grid.width * grid.scale) as usize, rows as usize];
        self.dispatch(FINISH_STRIP, grid, &[y_start, rows], work)
    }

    fn finish(&mut self, grid: &TileGrid) -> Result<()> {
        self.dispatch(FINISH, grid, &[], [self.pixels, 1])
    }
}

/// Pipelines and reusable buffers of the Vulkan page tiler; buffers grow to the
/// largest page seen.
pub(crate) struct VulkanTiler {
    device: umzi_vulkan::ash::Device,
    descriptor_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipelines: [vk::Pipeline; MODES],
    descriptor_pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    arena: Option<Buffer>,
    staging: Option<Buffer>,
    args: Option<Buffer>,
}

impl Drop for VulkanTiler {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.arena = None;
            self.staging = None;
            self.args = None;
            for &pipeline in &self.pipelines {
                self.device.destroy_pipeline(pipeline, None);
            }
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_layout, None);
        }
    }
}

/// Reuses `slot`'s buffer when it holds `bytes`, else replaces it.
fn ensure<'a>(
    context: &Context,
    slot: &'a mut Option<Buffer>,
    bytes: u64,
    usage: vk::BufferUsageFlags,
    host_visible: bool,
) -> Result<&'a mut Buffer> {
    if slot.as_ref().is_some_and(|b| b.bytes >= bytes) {
        return Ok(slot.as_mut().expect("checked above"));
    }
    *slot = None;
    let buffer = Buffer::allocate(context, bytes.max(4), usage, host_visible).map_err(vk_err)?;
    Ok(slot.insert(buffer))
}

fn align(bytes: usize) -> usize {
    bytes.div_ceil(256) * 256
}

impl VulkanTiler {
    pub fn new(context: &Context) -> Result<Self> {
        if !context.storage8 {
            return Err(InferError::Unimplemented(
                "Vulkan page tiling without storageBuffer8BitAccess",
            ));
        }
        let device = context.device().clone();
        let bindings: Vec<_> = (0..4)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let mut tiler = Self {
            device: device.clone(),
            descriptor_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipelines: [vk::Pipeline::null(); MODES],
            descriptor_pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            arena: None,
            staging: None,
            args: None,
        };
        let build = |tiler: &mut Self| -> umzi_vulkan::Result<()> {
            tiler.descriptor_layout = unsafe {
                device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
            }
            .check("Create Vulkan tiling descriptor layout")?;
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(4)];
            let layouts = [tiler.descriptor_layout];
            tiler.pipeline_layout = unsafe {
                device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&layouts)
                        .push_constant_ranges(&ranges),
                    None,
                )
            }
            .check("Create Vulkan tiling pipeline layout")?;
            let entry = [vk::SpecializationMapEntry::default().size(4)];
            for mode in 0..MODES {
                let value = (mode as i32).to_ne_bytes();
                let specialization = vk::SpecializationInfo::default()
                    .map_entries(&entry)
                    .data(&value);
                tiler.pipelines[mode] = context.create_pipeline(
                    tiler.pipeline_layout,
                    vk::PipelineCache::null(),
                    shaders::TILING,
                    Some(&specialization),
                    false,
                )?;
            }
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(4)];
            tiler.descriptor_pool = unsafe {
                device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
            }
            .check("Create Vulkan tiling descriptor pool")?;
            tiler.set = unsafe {
                device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(tiler.descriptor_pool)
                        .set_layouts(&layouts),
                )
            }
            .check("Allocate Vulkan tiling descriptor set")?[0];
            Ok(())
        };
        build(&mut tiler).map_err(vk_err)?;
        Ok(tiler)
    }

    /// Runs one planned page; `input` and `output` are interleaved HWC.
    pub fn run(
        &mut self,
        context: &Context,
        page: &PagePlan,
        model: &ModelBatch,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<()> {
        if page.grid.input_half != 0 || page.grid.output_half != 0 || page.grid.even != 0 {
            return Err(InferError::Unimplemented(
                "FP16 model I/O or even layouts on the Vulkan page tiler",
            ));
        }
        // Tiler arena: page bytes, sums, weights, then the result (or over the sums).
        let sums_offset = align(page.source_size);
        let weights_offset = sums_offset + align(page.sum_size);
        let result_offset = if page.reuse_sums {
            sums_offset
        } else {
            weights_offset + align(page.weight_size)
        };
        let arena_bytes = (result_offset + page.result_size).max(weights_offset + page.weight_size);
        let limit = (context.limits.max_storage_buffer_range as usize).min(i32::MAX as usize);
        if arena_bytes > limit {
            return Err(InferError::OutOfMemory(
                "The page exceeds the Vulkan storage buffer limit; tile a smaller page".into(),
            ));
        }
        let mut args = Vec::with_capacity(HEADER_INTS + 64 * RECORD_INTS);
        args.extend((0..256).map(|v| (v as f32 / 255.0).to_bits() as i32));
        let result_index = if page.raw {
            result_offset / 4
        } else {
            result_offset
        };
        args.extend([
            0,
            (sums_offset / 4) as i32,
            (weights_offset / 4) as i32,
            result_index as i32,
            narrow(model.input_offset / 4, "Vulkan model input offset")?,
            narrow(model.output_offset / 4, "Vulkan model output offset")?,
            0,
            0,
        ]);
        let mut steps = Steps {
            args,
            steps: Vec::new(),
            pixels: page.num_pixels,
        };
        PageWalk::new(page).run(&mut steps)?;

        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let src = vk::BufferUsageFlags::TRANSFER_SRC;
        let dst = vk::BufferUsageFlags::TRANSFER_DST;
        let arena = ensure(
            context,
            &mut self.arena,
            arena_bytes as u64,
            storage | src | dst,
            false,
        )?
        .handle;
        let staging_bytes = page.source_size.max(page.result_size);
        let staging = ensure(
            context,
            &mut self.staging,
            staging_bytes as u64,
            src | dst,
            true,
        )?;
        staging.mapped()[..page.source_size].copy_from_slice(&input[..page.source_size]);
        staging.flush().map_err(vk_err)?;
        let staging = staging.handle;
        let args_bytes = (steps.args.len() * 4) as u64;
        let args_buffer = ensure(context, &mut self.args, args_bytes, storage, true)?;
        for (chunk, value) in args_buffer
            .mapped()
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&steps.args)
        {
            chunk.copy_from_slice(&value.to_ne_bytes());
        }
        args_buffer.flush().map_err(vk_err)?;
        let args_buffer = args_buffer.handle;

        let infos = [
            [vk::DescriptorBufferInfo::default()
                .buffer(args_buffer)
                .range(args_bytes)],
            [vk::DescriptorBufferInfo::default()
                .buffer(arena)
                .range(arena_bytes as u64)],
            [vk::DescriptorBufferInfo::default()
                .buffer(arena)
                .range(arena_bytes as u64)],
            [vk::DescriptorBufferInfo::default()
                .buffer(model.arena)
                .range(model.arena_bytes)],
        ];
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };

        let command = context.allocate_command().map_err(vk_err)?;
        let recorded = self.record(
            context,
            command,
            page,
            model,
            &steps.steps,
            [arena, staging],
            result_offset,
        );
        let run = recorded.and_then(|()| context.submit(command));
        context.free_command(command);
        run.map_err(vk_err)?;

        let staging = self.staging.as_mut().expect("allocated above");
        staging.invalidate().map_err(vk_err)?;
        output[..page.result_size].copy_from_slice(&staging.mapped()[..page.result_size]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        &self,
        context: &Context,
        command: vk::CommandBuffer,
        page: &PagePlan,
        model: &ModelBatch,
        steps: &[Step],
        [arena, staging]: [vk::Buffer; 2],
        result_offset: usize,
    ) -> umzi_vulkan::Result<()> {
        let device = &self.device;
        let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let rw = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
        context.begin(command, vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)?;
        unsafe {
            device.cmd_copy_buffer(
                command,
                staging,
                arena,
                &[vk::BufferCopy::default().size(page.source_size as u64)],
            );
            if page.grid.overlap != 0 {
                let sums = align(page.source_size) as u64;
                device.cmd_fill_buffer(command, arena, sums, page.sum_size as u64, 0);
                let weights = sums + align(page.sum_size) as u64;
                device.cmd_fill_buffer(command, arena, weights, page.weight_size as u64, 0);
            }
        }
        context.barrier(
            command,
            transfer,
            compute,
            vk::AccessFlags::TRANSFER_WRITE,
            rw,
        );
        let bind = || unsafe {
            device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[self.set],
                &[],
            );
        };
        bind();
        for step in steps {
            match *step {
                Step::Dispatch {
                    mode,
                    groups,
                    record,
                } => unsafe {
                    device.cmd_bind_pipeline(
                        command,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipelines[mode],
                    );
                    device.cmd_push_constants(
                        command,
                        self.pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        &record.to_ne_bytes(),
                    );
                    device.cmd_dispatch(command, groups[0], groups[1], 1);
                },
                Step::Model => {
                    unsafe { device.cmd_execute_commands(command, &[model.command]) };
                    // Executed commands leave the bound pipeline and sets undefined.
                    bind();
                }
            }
            context.barrier(command, compute, compute, rw, rw);
        }
        context.barrier(
            command,
            compute,
            transfer,
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::TRANSFER_READ,
        );
        unsafe {
            device.cmd_copy_buffer(
                command,
                arena,
                staging,
                &[vk::BufferCopy::default()
                    .src_offset(result_offset as u64)
                    .size(page.result_size as u64)],
            );
        }
        context.barrier(
            command,
            transfer,
            vk::PipelineStageFlags::HOST,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::HOST_READ,
        );
        unsafe { device.end_command_buffer(command) }.check("Finish Vulkan page command buffer")
    }
}
