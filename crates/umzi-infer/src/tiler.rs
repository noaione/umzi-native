use std::ffi::c_void;

use umzi_common::model::Dtype;
use umzi_common::tiling::{
    OverlapMethod, PageFormat, TileGroup, TileLayout, TilingOptions, plan_tiles, tile_origin,
};
use umzi_common::{ModelInfo, Shape};
use umzi_cuda::kernels::tiling_images;
use umzi_cuda::sys::cuda::{CUdeviceptr, CUfunction};
use umzi_cuda::{
    CudaError, CudaModule, CudaStream, DeviceBuffer, PinnedBuffer, PrimaryContext, launch_kernel,
    memset_d32_async,
};

use crate::error::{InferError, Result};
use crate::kernel::KernelSession;

#[repr(C)]
#[derive(Clone, Copy)]
struct TileGrid {
    width: i32,
    height: i32,
    input_channels: i32,
    output_channels: i32,
    tile_h: i32,
    tile_w: i32,
    batch: i32,
    overlap: i32,
    context: i32,
    scale: i32,
    step_x: i32,
    step_y: i32,
    columns: i32,
    rows: i32,
    background: i32,
    input_half: i32,
    output_half: i32,
    raw: i32,
    row: i32,
    column: i32,
    page_rows: i32,
    page_columns: i32,
    replicate: i32,
    strip_height: i32,
    centered: i32,
    flush_edges: i32,
    even: i32,
}

struct EdgeEntry {
    shape: Shape,
    kernel: Box<dyn KernelSession>,
}

pub struct PageTiler {
    primary: PrimaryContext,
    _module: CudaModule,
    stream: CudaStream,
    extract: CUfunction,
    copy: CUfunction,
    blend: CUfunction,
    finish: CUfunction,
    finish_strip: CUfunction,
    staging: PinnedBuffer,
    edges: Vec<EdgeEntry>,
}

unsafe impl Send for PageTiler {}

impl PageTiler {
    pub fn new(device_id: i32) -> Result<Self> {
        let primary = PrimaryContext::retain(device_id)?;
        let _scope = primary.scope()?;
        let (cubins, ptx) = tiling_images();
        let (module, _) = primary.load_kernel_module(cubins, ptx)?;
        let extract = module.function("extract_tiles")?;
        let copy = module.function("copy_tiles")?;
        let blend = module.function("blend_tiles")?;
        let finish = module.function("finish_page")?;
        let finish_strip = module.function("finish_strip")?;
        let stream = CudaStream::new_non_blocking(primary.context)?;
        Ok(Self {
            primary,
            _module: module,
            stream,
            extract,
            copy,
            blend,
            finish,
            finish_strip,
            staging: PinnedBuffer::alloc(0)?,
            edges: Vec::new(),
        })
    }

    fn host_staging(&mut self, bytes: usize) -> Result<*mut u8> {
        if bytes > self.staging.len() {
            self.staging = PinnedBuffer::alloc(0)?;
            self.staging = PinnedBuffer::alloc(bytes)?;
        }
        Ok(self.staging.as_mut_ptr().cast())
    }

    fn edge_runner<F>(
        &mut self,
        base_kernel: &dyn KernelSession,
        shape: Shape,
        open_edge: &mut F,
    ) -> Result<&mut dyn KernelSession>
    where
        F: FnMut(&dyn KernelSession) -> Result<Box<dyn KernelSession>>,
    {
        if let Some(pos) = self.edges.iter().position(|e| e.shape == shape) {
            let entry = self.edges.remove(pos);
            self.edges.push(entry);
            return Ok(&mut *self.edges.last_mut().unwrap().kernel);
        }

        let mut runner = if self.edges.len() == 3 {
            self.stream.synchronize()?;
            Some(self.edges.remove(0).kernel)
        } else {
            None
        };

        loop {
            if runner.is_none() {
                runner = Some(open_edge(base_kernel)?);
            }
            match runner.as_mut().unwrap().prepare_shape(shape) {
                Ok(()) => break,
                Err(err @ InferError::Cuda(CudaError::OutOfMemory { .. }))
                | Err(err @ InferError::OutOfMemory(_)) => {
                    if self.edges.is_empty() {
                        return Err(err);
                    }
                    self.stream.synchronize()?;
                    self.edges.remove(0);
                }
                Err(err) => return Err(err),
            }
        }

        self.edges.push(EdgeEntry {
            shape,
            kernel: runner.unwrap(),
        });
        Ok(&mut *self.edges.last_mut().unwrap().kernel)
    }
}

impl Drop for PageTiler {
    fn drop(&mut self) {
        if self.primary.scope().is_ok() {
            let _ = self.stream.synchronize();
        }
    }
}

fn checked_mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| InferError::InvalidArgument("Umzi tiling buffer size overflow".into()))
}

fn launch_1d(
    function: CUfunction,
    stream: umzi_cuda::sys::cuda::CUstream,
    work: usize,
    params: &mut [*mut c_void],
    tiles: u32,
) -> Result<()> {
    let threads = 256u32;
    let blocks = if work > 0 {
        (1 + (work - 1) / (threads as usize)).min(65535) as u32
    } else {
        1
    };
    launch_kernel(
        function,
        stream,
        (blocks, tiles.min(65535), 1),
        (threads, 1, 1),
        0,
        params,
    )?;
    Ok(())
}

fn gcd(mut a: i32, mut b: i32) -> i32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.abs().max(1)
}

#[allow(clippy::too_many_arguments)]
fn flush_rows(
    finish_strip_fn: CUfunction,
    stream: umzi_cuda::sys::cuda::CUstream,
    out_height: i32,
    out_width: i32,
    ready_y: i32,
    committed_y: &mut i32,
    mut grid: TileGrid,
    mut sums: CUdeviceptr,
    mut weights: CUdeviceptr,
    mut destination: CUdeviceptr,
) -> Result<()> {
    let ready = out_height.min(ready_y);
    if ready <= *committed_y {
        return Ok(());
    }
    let mut rows_done = ready - *committed_y;
    let threads = 256u32;
    let bx = (1 + (out_width - 1) / (threads as i32)).min(65535) as u32;
    let by = rows_done.min(65535) as u32;
    let mut cy = *committed_y;
    launch_kernel(
        finish_strip_fn,
        stream,
        (bx, by, 1),
        (threads, 1, 1),
        0,
        &mut [
            (&mut grid as *mut TileGrid).cast(),
            (&mut sums as *mut CUdeviceptr).cast(),
            (&mut weights as *mut CUdeviceptr).cast(),
            (&mut destination as *mut CUdeviceptr).cast(),
            (&mut cy as *mut i32).cast(),
            (&mut rows_done as *mut i32).cast(),
        ],
    )?;
    *committed_y = ready;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn submit_range<F>(
    model: &mut dyn KernelSession,
    stream: umzi_cuda::sys::cuda::CUstream,
    extract_fn: CUfunction,
    copy_fn: CUfunction,
    blend_fn: CUfunction,
    begin: u64,
    end: u64,
    group: &TileGroup,
    grid: TileGrid,
    mut page: CUdeviceptr,
    mut tile_input: CUdeviceptr,
    mut tile_output: CUdeviceptr,
    mut sums: CUdeviceptr,
    mut weights: CUdeviceptr,
    mut destination: CUdeviceptr,
    mut on_batch: F,
    committed_y: &mut i32,
    check_strip: bool,
) -> Result<()>
where
    F: FnMut(i32, &mut i32) -> Result<()>,
{
    let out_width = grid.width * grid.scale;
    let out_height = grid.height * grid.scale;
    let output_w = (grid.tile_w - 2 * grid.context) * grid.scale;
    let output_h = (grid.tile_h - 2 * grid.context) * grid.scale;
    let even_scale = if grid.even != 0 { grid.scale } else { 0 };
    let flush = grid.flush_edges != 0;

    let column_start = |col: i32| -> i32 {
        tile_origin(
            grid.column + col,
            grid.page_columns,
            out_width,
            output_w,
            grid.step_x * grid.scale,
            flush,
            even_scale,
        )
    };
    let row_start = |row: i32| -> i32 {
        tile_origin(
            grid.row + row,
            grid.page_rows,
            out_height,
            output_h,
            grid.step_y * grid.scale,
            flush,
            even_scale,
        )
    };

    let input_plane = checked_mul(grid.tile_h as usize, grid.tile_w as usize)?;
    let output_plane = checked_mul(output_h as usize, output_w as usize)?;

    let mut first = begin;
    while first < end {
        let mut real = (grid.batch as u64).min(end - first) as i32;
        let mut first_column = (first % (grid.columns as u64)) as i32;
        let mut first_row = (first / (grid.columns as u64)) as i32;
        let mut grid_arg = grid;
        launch_1d(
            extract_fn,
            stream,
            input_plane,
            &mut [
                (&mut grid_arg as *mut TileGrid).cast(),
                (&mut page as *mut CUdeviceptr).cast(),
                (&mut tile_input as *mut CUdeviceptr).cast(),
                (&mut first_column as *mut i32).cast(),
                (&mut first_row as *mut i32).cast(),
                (&mut real as *mut i32).cast(),
            ],
            grid.batch as u32,
        )?;
        model.enqueue_device(group.shape, tile_input, tile_output, stream)?;

        if grid.overlap == 0 {
            let mut grid_arg = grid;
            launch_1d(
                copy_fn,
                stream,
                output_plane,
                &mut [
                    (&mut grid_arg as *mut TileGrid).cast(),
                    (&mut tile_output as *mut CUdeviceptr).cast(),
                    (&mut destination as *mut CUdeviceptr).cast(),
                    (&mut first_column as *mut i32).cast(),
                    (&mut first_row as *mut i32).cast(),
                    (&mut real as *mut i32).cast(),
                ],
                real as u32,
            )?;
            first += grid.batch as u64;
            continue;
        }

        let last = first + (real as u64) - 1;
        let last_row = (last / (grid.columns as u64)) as i32;
        let one_row = first_row == last_row;
        let mut left = column_start(if one_row { first_column } else { 0 });
        let mut top = row_start(first_row);
        let right_start = column_start(if one_row {
            (last % (grid.columns as u64)) as i32
        } else {
            grid.columns - 1
        });
        let bottom_start = row_start(last_row);
        let mut region_width = right_start - left + output_w.min(out_width - right_start);
        let mut region_height = bottom_start - top + output_h.min(out_height - bottom_start);
        if check_strip
            && grid.strip_height > 0
            && top + region_height - *committed_y > grid.strip_height
        {
            return Err(InferError::InvalidArgument(format!(
                "GPU tiling strip of {} rows is smaller than the {} rows still being blended",
                grid.strip_height,
                top + region_height - *committed_y
            )));
        }

        let threads = 256u32;
        let bx = (1 + (region_width - 1) / (threads as i32)).min(65535) as u32;
        let by = region_height.min(65535) as u32;
        let mut first_val = first;
        let mut grid_arg = grid;
        launch_kernel(
            blend_fn,
            stream,
            (bx, by, 1),
            (threads, 1, 1),
            0,
            &mut [
                (&mut grid_arg as *mut TileGrid).cast(),
                (&mut tile_output as *mut CUdeviceptr).cast(),
                (&mut sums as *mut CUdeviceptr).cast(),
                (&mut weights as *mut CUdeviceptr).cast(),
                (&mut first_val as *mut u64).cast(),
                (&mut real as *mut i32).cast(),
                (&mut left as *mut i32).cast(),
                (&mut top as *mut i32).cast(),
                (&mut region_width as *mut i32).cast(),
                (&mut region_height as *mut i32).cast(),
            ],
        )?;

        let next_row = if first + (real as u64) < end {
            ((first + (real as u64)) / (grid.columns as u64)) as i32
        } else {
            -1
        };
        on_batch(next_row, committed_y)?;
        first += grid.batch as u64;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_tiled<F>(
    kernel: &mut dyn KernelSession,
    tiler_slot: &mut Option<PageTiler>,
    device_id: i32,
    height: u32,
    width: u32,
    options: TilingOptions,
    input: &[u8],
    output: &mut [u8],
    mut open_edge: Option<F>,
) -> Result<()>
where
    F: FnMut(&dyn KernelSession) -> Result<Box<dyn KernelSession>>,
{
    let model: ModelInfo = kernel.model_info();
    let use_centered = options.overlap_method == OverlapMethod::Centered;
    let even = options.layout != TileLayout::Default;
    let max_dim = height.max(width).max(options.tile_size);
    if model.scale == 0
        || height == 0
        || width == 0
        || options.tile_size == 0
        || options.batch_size == 0
        || max_dim > (i32::MAX as u32) / model.scale
        || options.batch_size > i32::MAX as u32
        || model.context > (options.tile_size - 1) / 2
        || (model.context != 0 && model.scale != 1)
        || (!use_centered && options.overlap >= options.tile_size - 2 * model.context)
        || (options.background != 0 && options.background != 255)
    {
        return Err(InferError::InvalidArgument(
            "Invalid GPU tiling dimensions, overlap, background, or output format".into(),
        ));
    }

    let channels = kernel.tensors().input.shape.dimensions[1];
    let core = options.tile_size - 2 * model.context;
    let overlap = if use_centered {
        options.overlap.min(core / 2)
    } else {
        options.overlap
    };
    let centered = use_centered && overlap > 0;
    let variable = open_edge.is_some();
    let flush_edges = centered && !variable;
    let constraints = kernel.tiling_constraints();

    let plan = plan_tiles(
        channels,
        constraints,
        |s| {
            kernel
                .describe(s)
                .map_err(|e| umzi_common::CommonError::InvalidInput(e.to_string()))
        },
        height as i32,
        width as i32,
        options.tile_size as i32,
        options.batch_size as i32,
        overlap as i32,
        model.context as i32,
        model.scale as i32,
        variable,
        even,
        options.layout == TileLayout::Even,
    )?;

    let first_io = &plan.groups[0].io;
    let output_channels = first_io.output.shape.dimensions[1];
    let input_elem = first_io.input.dtype.element_bytes();
    let output_elem = first_io.output.dtype.element_bytes();
    if channels == 0
        || channels > i32::MAX as u32
        || output_channels == 0
        || output_channels > i32::MAX as u32
    {
        return Err(InferError::InvalidArgument(
            "Invalid GPU tiling channel count".into(),
        ));
    }

    let mut max_input = 0usize;
    let mut max_output = 0usize;
    for group in &plan.groups {
        let dims = group.shape.dimensions;
        let out_t = &group.io.output;
        let out_h = (dims[2] - 2 * model.context) * model.scale;
        let out_w = (dims[3] - 2 * model.context) * model.scale;
        if out_t.shape.rank != 4
            || out_t.shape.dimensions[0] != dims[0]
            || out_t.shape.dimensions[1] != output_channels
            || out_t.shape.dimensions[2] != out_h
            || out_t.shape.dimensions[3] != out_w
            || group.io.input.dtype != first_io.input.dtype
            || out_t.dtype != first_io.output.dtype
        {
            return Err(InferError::InvalidArgument(
                "GPU tiling requires NCHW and the model's declared scale and context".into(),
            ));
        }
        let in_sz = checked_mul(
            checked_mul(dims[2] as usize, dims[3] as usize)?,
            checked_mul(
                dims[0] as usize,
                checked_mul(channels as usize, input_elem)?,
            )?,
        )?;
        let out_sz = checked_mul(
            checked_mul(out_h as usize, out_w as usize)?,
            checked_mul(
                dims[0] as usize,
                checked_mul(output_channels as usize, output_elem)?,
            )?,
        )?;
        if group.io.input.bytes != in_sz as u64 || out_t.bytes != out_sz as u64 {
            return Err(InferError::InvalidArgument(
                "GPU tiling requires contiguous model I/O".into(),
            ));
        }
        max_input = max_input.max(in_sz);
        max_output = max_output.max(out_sz);
    }

    let out_width = (width * model.scale) as i32;
    let out_height = (height * model.scale) as i32;
    let num_pixels = checked_mul(out_width as usize, out_height as usize)?;
    let num_values = checked_mul(num_pixels, output_channels as usize)?;
    let raw = options.output_format == PageFormat::Float32;
    let source_size = checked_mul(
        checked_mul(width as usize, height as usize)?,
        channels as usize,
    )?;
    let result_size = checked_mul(num_values, if raw { 4 } else { 1 })?;
    if input.len() < source_size || output.len() < result_size {
        return Err(InferError::InvalidArgument(
            "Invalid GPU tiling page buffers".into(),
        ));
    }

    let tile_h = plan.groups[0].shape.dimensions[2] as i32;
    let tile_w = plan.groups[0].shape.dimensions[3] as i32;
    let core_h = (if even {
        tile_h
    } else {
        options.tile_size as i32
    }) - 2 * (model.context as i32);
    let step_y = 1.max(core_h - (overlap as i32));
    let core_w = (if even {
        tile_w
    } else {
        options.tile_size as i32
    }) - 2 * (model.context as i32);
    let step_x = 1.max(core_w - (overlap as i32));
    let output_step = step_y * (model.scale as i32);

    let sequential = plan
        .groups
        .iter()
        .all(|g| g.row == 0 && g.column == 0 && g.rows == plan.rows && g.columns == plan.columns);

    let mut strip_h = 0i32;
    if overlap > 0 && !raw {
        if sequential {
            let max_batch = plan
                .groups
                .iter()
                .map(|g| g.shape.dimensions[0] as i32)
                .max()
                .unwrap_or(1);
            let tile_out_h = core_h * (model.scale as i32);
            let max_batch_rows = if max_batch > 1 {
                1 + (max_batch - 2) / plan.columns
            } else {
                0
            };
            strip_h = out_height
                .min(((max_batch_rows as i64) * (output_step as i64) + (tile_out_h as i64)) as i32);
        } else {
            let mut b_start = 0usize;
            while b_start < plan.groups.len() {
                let mut b_end = b_start + 1;
                while b_end < plan.groups.len()
                    && plan.groups[b_end].row == plan.groups[b_start].row
                {
                    b_end += 1;
                }
                let band_tile_h = plan.groups[b_start].shape.dimensions[2] as i32;
                let band_out_h = (band_tile_h - 2 * (model.context as i32)) * (model.scale as i32);
                if b_end - b_start == 1 {
                    let g = &plan.groups[b_start];
                    let g_batch = g.shape.dimensions[0] as i32;
                    let max_batch_rows = (g_batch - 1 + g.columns - 1) / g.columns;
                    strip_h =
                        strip_h.max(out_height.min(max_batch_rows * output_step + band_out_h));
                } else {
                    let mut chunk_rows = 1i32;
                    for g in &plan.groups[b_start..b_end] {
                        let g_batch = g.shape.dimensions[0] as i32;
                        let g_rows = (g_batch + g.columns - 1) / g.columns;
                        chunk_rows = chunk_rows.max(g_rows);
                    }
                    let b0 = plan.groups[b_start].shape.dimensions[0] as i32;
                    let c0 = plan.groups[b_start].columns;
                    let cycle = b0 / gcd(b0, c0);
                    if cycle <= 4 {
                        chunk_rows = chunk_rows.max(cycle);
                    }
                    strip_h =
                        strip_h.max(out_height.min((chunk_rows - 1) * output_step + band_out_h));
                }
                b_start = b_end;
            }
        }
        if strip_h >= out_height {
            strip_h = 0;
        }
    }

    let mut grid = TileGrid {
        width: width as i32,
        height: height as i32,
        input_channels: channels as i32,
        output_channels: output_channels as i32,
        tile_h: 0,
        tile_w: 0,
        batch: 0,
        overlap: overlap as i32,
        context: model.context as i32,
        scale: model.scale as i32,
        step_x,
        step_y,
        columns: 0,
        rows: 0,
        background: options.background as i32,
        input_half: i32::from(first_io.input.dtype == Dtype::Float16),
        output_half: i32::from(first_io.output.dtype == Dtype::Float16),
        raw: i32::from(raw),
        row: 0,
        column: 0,
        page_rows: plan.rows,
        page_columns: plan.columns,
        replicate: i32::from(plan.replicate),
        strip_height: strip_h,
        centered: i32::from(centered),
        flush_edges: i32::from(flush_edges),
        even: i32::from(even && overlap > 0),
    };

    if tiler_slot.is_none() {
        *tiler_slot = Some(PageTiler::new(device_id)?);
    }
    let tiler = tiler_slot.as_mut().unwrap();
    let _scope = tiler.primary.scope()?;

    match kernel.prepare_shape(plan.groups[0].shape) {
        Ok(()) => {}
        Err(err @ InferError::Cuda(CudaError::OutOfMemory { .. }))
        | Err(err @ InferError::OutOfMemory(_)) => {
            if tiler.edges.is_empty() {
                return Err(err);
            }
            tiler.edges.clear();
            kernel.prepare_shape(plan.groups[0].shape)?;
        }
        Err(err) => return Err(err),
    }

    let ring_strip = grid.overlap != 0 && !raw && grid.strip_height > 0;
    let accum_pixels = if ring_strip {
        checked_mul(out_width as usize, grid.strip_height as usize)?
    } else {
        num_pixels
    };
    let accum_values = checked_mul(accum_pixels, output_channels as usize)?;
    let sum_size = if grid.overlap != 0 {
        checked_mul(accum_values, 4)?
    } else {
        0
    };
    let weight_size = if grid.overlap != 0 {
        checked_mul(accum_pixels, 4)?
    } else {
        0
    };
    let reuse_sums = raw && grid.overlap != 0;
    let host_size = source_size.max(result_size);

    let mut raw_staging = if raw {
        Some(PinnedBuffer::alloc(host_size)?)
    } else {
        None
    };
    let host_ptr: *mut u8 = if let Some(buf) = &mut raw_staging {
        buf.as_mut_ptr().cast()
    } else {
        tiler.host_staging(host_size)?
    };

    let mut arena_bytes = 0usize;
    let mut reserve = |bytes: usize| -> Result<usize> {
        let alignment = 256usize;
        let remaining = usize::MAX - arena_bytes;
        if bytes > remaining - (alignment - 1) {
            return Err(InferError::InvalidArgument(
                "GPU tiling arena size overflow".into(),
            ));
        }
        let offset = arena_bytes;
        arena_bytes += (bytes + alignment - 1) & !(alignment - 1);
        Ok(offset)
    };
    let page_offset = reserve(source_size)?;
    let input_offset = reserve(max_input)?;
    let output_offset = reserve(max_output)?;
    let sums_offset = reserve(sum_size)?;
    let weights_offset = reserve(weight_size)?;
    let result_offset = if reuse_sums {
        sums_offset
    } else {
        reserve(result_size)?
    };

    let ctx = tiler.primary.context;
    let dev = tiler.primary.device;
    let arena = match DeviceBuffer::alloc(ctx, dev, arena_bytes, "GPU tiling arena") {
        Ok(buf) => buf,
        Err(err @ CudaError::OutOfMemory { .. }) => {
            if tiler.edges.is_empty() {
                return Err(err.into());
            }
            tiler.edges.clear();
            DeviceBuffer::alloc(ctx, dev, arena_bytes, "GPU tiling arena")?
        }
        Err(err) => return Err(err.into()),
    };

    let page = arena.as_ptr() + page_offset as u64;
    let tile_input = arena.as_ptr() + input_offset as u64;
    let tile_output = arena.as_ptr() + output_offset as u64;
    let mut sums = arena.as_ptr() + sums_offset as u64;
    let mut weights = arena.as_ptr() + weights_offset as u64;
    let mut destination = arena.as_ptr() + result_offset as u64;

    unsafe {
        std::ptr::copy_nonoverlapping(input.as_ptr(), host_ptr, source_size);
    }

    let stream = tiler.stream.raw();
    let extract_fn = tiler.extract;
    let copy_fn = tiler.copy;
    let blend_fn = tiler.blend;
    let finish_fn = tiler.finish;
    let finish_strip_fn = tiler.finish_strip;

    let run = (|| -> Result<()> {
        let driver = umzi_cuda::CudaRuntime::driver()?;
        umzi_cuda::check_cuda(
            unsafe { (driver.cu_memcpy_h_to_d_async)(page, host_ptr.cast(), source_size, stream) },
            "Upload input page",
        )?;
        if grid.overlap != 0 {
            memset_d32_async(sums, 0, accum_values, stream)?;
            memset_d32_async(weights, 0, accum_pixels, stream)?;
        }

        let set_group = |g: &TileGroup, grid: &mut TileGrid| {
            grid.row = g.row;
            grid.column = g.column;
            grid.rows = g.rows;
            grid.columns = g.columns;
            grid.batch = g.shape.dimensions[0] as i32;
            grid.tile_h = g.shape.dimensions[2] as i32;
            grid.tile_w = g.shape.dimensions[3] as i32;
        };

        let mut committed_y = 0i32;

        if !ring_strip {
            for (i, group) in plan.groups.iter().enumerate() {
                set_group(group, &mut grid);
                let total = if group.tiles != 0 {
                    group.first + group.tiles
                } else {
                    (grid.columns as u64) * (grid.rows as u64)
                };
                if i == 0 {
                    submit_range(
                        kernel,
                        stream,
                        extract_fn,
                        copy_fn,
                        blend_fn,
                        group.first,
                        total,
                        group,
                        grid,
                        page,
                        tile_input,
                        tile_output,
                        sums,
                        weights,
                        destination,
                        |_, _| Ok(()),
                        &mut committed_y,
                        false,
                    )?;
                } else {
                    let oe = open_edge.as_mut().unwrap();
                    let runner = tiler.edge_runner(kernel, group.shape, oe)?;
                    submit_range(
                        runner,
                        stream,
                        extract_fn,
                        copy_fn,
                        blend_fn,
                        group.first,
                        total,
                        group,
                        grid,
                        page,
                        tile_input,
                        tile_output,
                        sums,
                        weights,
                        destination,
                        |_, _| Ok(()),
                        &mut committed_y,
                        false,
                    )?;
                }
            }
            if grid.overlap != 0 {
                launch_1d(
                    finish_fn,
                    stream,
                    num_pixels,
                    &mut [
                        (&mut grid as *mut TileGrid).cast(),
                        (&mut sums as *mut CUdeviceptr).cast(),
                        (&mut weights as *mut CUdeviceptr).cast(),
                        (&mut destination as *mut CUdeviceptr).cast(),
                    ],
                    1,
                )?;
            }
        } else if sequential {
            let even_scale = if grid.even != 0 { grid.scale } else { 0 };
            let row_start_fn = |row: i32| -> i32 {
                tile_origin(
                    row,
                    plan.rows,
                    out_height,
                    core_h * (model.scale as i32),
                    output_step,
                    flush_edges,
                    even_scale,
                )
            };
            for (i, group) in plan.groups.iter().enumerate() {
                set_group(group, &mut grid);
                let total = if group.tiles != 0 {
                    group.first + group.tiles
                } else {
                    (grid.columns as u64) * (grid.rows as u64)
                };
                let next_group_first = plan.groups.get(i + 1).map(|g| g.first);
                let cols = grid.columns;
                let mut on_batch = |next_row: i32, cy: &mut i32| -> Result<()> {
                    let ready = if next_row >= 0 {
                        row_start_fn(next_row)
                    } else if let Some(nf) = next_group_first {
                        row_start_fn((nf / (cols as u64)) as i32)
                    } else {
                        out_height
                    };
                    flush_rows(
                        finish_strip_fn,
                        stream,
                        out_height,
                        out_width,
                        ready,
                        cy,
                        grid,
                        sums,
                        weights,
                        destination,
                    )
                };
                if i == 0 {
                    submit_range(
                        kernel,
                        stream,
                        extract_fn,
                        copy_fn,
                        blend_fn,
                        group.first,
                        total,
                        group,
                        grid,
                        page,
                        tile_input,
                        tile_output,
                        sums,
                        weights,
                        destination,
                        &mut on_batch,
                        &mut committed_y,
                        true,
                    )?;
                } else {
                    let oe = open_edge.as_mut().unwrap();
                    let runner = tiler.edge_runner(kernel, group.shape, oe)?;
                    submit_range(
                        runner,
                        stream,
                        extract_fn,
                        copy_fn,
                        blend_fn,
                        group.first,
                        total,
                        group,
                        grid,
                        page,
                        tile_input,
                        tile_output,
                        sums,
                        weights,
                        destination,
                        &mut on_batch,
                        &mut committed_y,
                        true,
                    )?;
                }
            }
        } else {
            let mut b_start = 0usize;
            while b_start < plan.groups.len() {
                let mut b_end = b_start + 1;
                while b_end < plan.groups.len()
                    && plan.groups[b_end].row == plan.groups[b_start].row
                {
                    b_end += 1;
                }
                let band_rows = plan.groups[b_start].rows;
                let band_row = plan.groups[b_start].row;
                let next_band_y = if b_end < plan.groups.len() {
                    plan.groups[b_end].row * output_step
                } else {
                    out_height
                };
                if b_end - b_start == 1 {
                    let group = &plan.groups[b_start];
                    set_group(group, &mut grid);
                    let total = if group.tiles != 0 {
                        group.first + group.tiles
                    } else {
                        (grid.columns as u64) * (grid.rows as u64)
                    };
                    let mut on_batch = |next_row: i32, cy: &mut i32| -> Result<()> {
                        let target_y = if next_row >= 0 {
                            (band_row + next_row) * output_step
                        } else {
                            next_band_y
                        };
                        flush_rows(
                            finish_strip_fn,
                            stream,
                            out_height,
                            out_width,
                            target_y,
                            cy,
                            grid,
                            sums,
                            weights,
                            destination,
                        )
                    };
                    if b_start == 0 {
                        submit_range(
                            kernel,
                            stream,
                            extract_fn,
                            copy_fn,
                            blend_fn,
                            group.first,
                            total,
                            group,
                            grid,
                            page,
                            tile_input,
                            tile_output,
                            sums,
                            weights,
                            destination,
                            &mut on_batch,
                            &mut committed_y,
                            true,
                        )?;
                    } else {
                        let oe = open_edge.as_mut().unwrap();
                        let runner = tiler.edge_runner(kernel, group.shape, oe)?;
                        submit_range(
                            runner,
                            stream,
                            extract_fn,
                            copy_fn,
                            blend_fn,
                            group.first,
                            total,
                            group,
                            grid,
                            page,
                            tile_input,
                            tile_output,
                            sums,
                            weights,
                            destination,
                            &mut on_batch,
                            &mut committed_y,
                            true,
                        )?;
                    }
                } else {
                    let mut chunk_rows = 1i32;
                    for g in &plan.groups[b_start..b_end] {
                        let g_batch = g.shape.dimensions[0] as i32;
                        let g_rows = (g_batch + g.columns - 1) / g.columns;
                        chunk_rows = chunk_rows.max(g_rows);
                    }
                    let b0 = plan.groups[b_start].shape.dimensions[0] as i32;
                    let c0 = plan.groups[b_start].columns;
                    let cycle = b0 / gcd(b0, c0);
                    if cycle <= 4 {
                        chunk_rows = chunk_rows.max(cycle);
                    }
                    let mut r = 0i32;
                    while r < band_rows {
                        let r_end = band_rows.min(r + chunk_rows);
                        for gi in b_start..b_end {
                            let group = &plan.groups[gi];
                            set_group(group, &mut grid);
                            let begin_idx = (r as u64) * (grid.columns as u64);
                            let end_idx = (r_end as u64) * (grid.columns as u64);
                            if gi == 0 {
                                submit_range(
                                    kernel,
                                    stream,
                                    extract_fn,
                                    copy_fn,
                                    blend_fn,
                                    begin_idx,
                                    end_idx,
                                    group,
                                    grid,
                                    page,
                                    tile_input,
                                    tile_output,
                                    sums,
                                    weights,
                                    destination,
                                    |_, _| Ok(()),
                                    &mut committed_y,
                                    true,
                                )?;
                            } else {
                                let oe = open_edge.as_mut().unwrap();
                                let runner = tiler.edge_runner(kernel, group.shape, oe)?;
                                submit_range(
                                    runner,
                                    stream,
                                    extract_fn,
                                    copy_fn,
                                    blend_fn,
                                    begin_idx,
                                    end_idx,
                                    group,
                                    grid,
                                    page,
                                    tile_input,
                                    tile_output,
                                    sums,
                                    weights,
                                    destination,
                                    |_, _| Ok(()),
                                    &mut committed_y,
                                    true,
                                )?;
                            }
                        }
                        let ready_y = if r_end < band_rows {
                            (band_row + r_end) * output_step
                        } else {
                            next_band_y
                        };
                        flush_rows(
                            finish_strip_fn,
                            stream,
                            out_height,
                            out_width,
                            ready_y,
                            &mut committed_y,
                            grid,
                            sums,
                            weights,
                            destination,
                        )?;
                        r += chunk_rows;
                    }
                }
                b_start = b_end;
            }
        }

        umzi_cuda::check_cuda(
            unsafe {
                (driver.cu_memcpy_d_to_h_async)(host_ptr.cast(), destination, result_size, stream)
            },
            "Download result page",
        )?;
        tiler.stream.synchronize()?;
        Ok(())
    })();

    if run.is_err() {
        let _ = tiler.stream.synchronize();
        return run;
    }

    unsafe {
        std::ptr::copy_nonoverlapping(host_ptr, output.as_mut_ptr(), result_size);
    }
    Ok(())
}
