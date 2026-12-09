use std::ffi::c_void;
use std::ops::Range;

use umzi_common::model::Dtype;
use umzi_common::tiling::{
    OverlapMethod, PageFormat, PlanTilesInput, TileGroup, TileLayout, TilePlan, TilingOptions,
    plan_tiles, tile_origin,
};
use umzi_common::{ModelInfo, Shape};
use umzi_cuda::kernels::tiling_images;
use umzi_cuda::sys::cuda::{CUdeviceptr, CUfunction};
use umzi_cuda::{
    CudaError, CudaModule, CudaStream, DeviceBuffer, PinnedBuffer, PrimaryContext, launch_kernel,
    memcpy_d_to_h_async, memcpy_h_to_d_async, memset_d32_async,
};

use crate::error::{InferError, Result, narrow};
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

impl TileGrid {
    /// Points the grid at `group`'s rectangle of tiles and its tile shape.
    fn select(&mut self, group: &TileGroup) -> Result<()> {
        self.row = group.row;
        self.column = group.column;
        self.rows = group.rows;
        self.columns = group.columns;
        self.batch = group_dim(group, 0)?;
        self.tile_h = group_dim(group, 2)?;
        self.tile_w = group_dim(group, 3)?;
        Ok(())
    }

    /// Tiles per row of the selected group's rectangle.
    fn column_count(&self) -> Result<u64> {
        narrow(self.columns, "GPU tiling column count")
    }

    /// One past the last tile index of `group`, once the grid has selected it.
    fn group_end(&self, group: &TileGroup) -> Result<u64> {
        if group.tiles != 0 {
            Ok(group.first + group.tiles)
        } else {
            let rows: u64 = narrow(self.rows, "GPU tiling row count")?;
            Ok(self.column_count()? * rows)
        }
    }
}

/// Dimension `axis` of a group's tile shape as the `int` the CUDA kernels take.
fn group_dim(group: &TileGroup, axis: usize) -> Result<i32> {
    narrow(group.shape.dimensions[axis], "GPU tiling tile dimension")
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

    /// Lends out the reusable pinned page buffer, grown to at least `bytes`.
    /// Put it back in `self.staging` once the page is done.
    fn take_staging(&mut self, bytes: usize) -> Result<PinnedBuffer> {
        let staging = std::mem::replace(&mut self.staging, PinnedBuffer::alloc(0)?);
        if bytes <= staging.len() {
            return Ok(staging);
        }
        // Free the smaller buffer before pinning the larger one.
        drop(staging);
        Ok(PinnedBuffer::alloc(bytes)?)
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
            return Ok(self.newest_edge());
        }

        let mut runner = if self.edges.len() == 3 {
            self.stream.synchronize()?;
            Some(self.edges.remove(0).kernel)
        } else {
            None
        };

        // On out-of-memory, evict the oldest edge session and retry with the same runner.
        let kernel = loop {
            let mut current = match runner.take() {
                Some(kernel) => kernel,
                None => open_edge(base_kernel)?,
            };
            match current.prepare_shape(shape) {
                Ok(()) => break current,
                Err(err @ InferError::Cuda(CudaError::OutOfMemory { .. }))
                | Err(err @ InferError::OutOfMemory(_)) => {
                    if self.edges.is_empty() {
                        return Err(err);
                    }
                    self.stream.synchronize()?;
                    self.edges.remove(0);
                    runner = Some(current);
                }
                Err(err) => return Err(err),
            }
        };

        self.edges.push(EdgeEntry { shape, kernel });
        Ok(self.newest_edge())
    }

    /// The most recently used edge session, which `edge_runner` always leaves last.
    fn newest_edge(&mut self) -> &mut dyn KernelSession {
        &mut *self
            .edges
            .last_mut()
            .expect("edge_runner pushes an edge session before returning it")
            .kernel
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
        narrow((1 + (work - 1) / 256).min(65535), "GPU tiling block count")?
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

/// Kernels, stream and device buffers shared by every batch submitted for one page.
#[derive(Clone, Copy)]
struct PageLaunch {
    stream: umzi_cuda::sys::cuda::CUstream,
    extract_fn: CUfunction,
    copy_fn: CUfunction,
    blend_fn: CUfunction,
    finish_strip_fn: CUfunction,
    page: CUdeviceptr,
    tile_input: CUdeviceptr,
    tile_output: CUdeviceptr,
    sums: CUdeviceptr,
    weights: CUdeviceptr,
    destination: CUdeviceptr,
    out_height: i32,
    out_width: i32,
    /// Rejects batches whose blend region no longer fits the ring strip.
    check_strip: bool,
}

/// Normalizes and writes every output row in `[committed_y, ready_y)`.
fn flush_rows(
    launch: &PageLaunch,
    mut grid: TileGrid,
    ready_y: i32,
    committed_y: &mut i32,
) -> Result<()> {
    let PageLaunch {
        stream,
        finish_strip_fn,
        mut sums,
        mut weights,
        mut destination,
        out_height,
        out_width,
        ..
    } = *launch;
    let ready = out_height.min(ready_y);
    if ready <= *committed_y {
        return Ok(());
    }
    let mut rows_done = ready - *committed_y;
    let threads = 256u32;
    let bx = narrow(
        (1 + (out_width - 1) / 256).min(65535),
        "GPU tiling output width",
    )?;
    let by = narrow(rows_done.min(65535), "GPU tiling row count")?;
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

fn submit_range(
    model: &mut dyn KernelSession,
    launch: &PageLaunch,
    group: &TileGroup,
    grid: TileGrid,
    tiles: Range<u64>,
    on_batch: &mut dyn FnMut(&PageLaunch, i32, &mut i32) -> Result<()>,
    committed_y: &mut i32,
) -> Result<()> {
    let PageLaunch {
        stream,
        extract_fn,
        copy_fn,
        blend_fn,
        mut page,
        mut tile_input,
        mut tile_output,
        mut sums,
        mut weights,
        mut destination,
        check_strip,
        ..
    } = *launch;
    let Range { start: begin, end } = tiles;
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

    let input_plane = checked_mul(
        narrow(grid.tile_h, "GPU tiling tile height")?,
        narrow(grid.tile_w, "GPU tiling tile width")?,
    )?;
    let output_plane = checked_mul(
        narrow(output_h, "GPU tiling output tile height")?,
        narrow(output_w, "GPU tiling output tile width")?,
    )?;
    let batch: u32 = narrow(grid.batch, "GPU tiling batch size")?;
    let columns = grid.column_count()?;

    let mut first = begin;
    while first < end {
        // Tiles in this batch: a full batch, or what is left of the range.
        let real_count = batch.min(u32::try_from(end - first).unwrap_or(u32::MAX));
        let mut real: i32 = narrow(real_count, "GPU tiling batch size")?;
        let mut first_column: i32 = narrow(first % columns, "GPU tiling tile column")?;
        let mut first_row: i32 = narrow(first / columns, "GPU tiling tile row")?;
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
            batch,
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
                real_count,
            )?;
            first += u64::from(batch);
            continue;
        }

        let last = first + u64::from(real_count) - 1;
        let last_row: i32 = narrow(last / columns, "GPU tiling tile row")?;
        let one_row = first_row == last_row;
        let mut left = column_start(if one_row { first_column } else { 0 });
        let mut top = row_start(first_row);
        let right_start = column_start(if one_row {
            narrow(last % columns, "GPU tiling tile column")?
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
        let bx = narrow(
            (1 + (region_width - 1) / 256).min(65535),
            "GPU tiling blend width",
        )?;
        let by = narrow(region_height.min(65535), "GPU tiling blend height")?;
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

        let next_row = if first + u64::from(real_count) < end {
            narrow(
                (first + u64::from(real_count)) / columns,
                "GPU tiling tile row",
            )?
        } else {
            -1
        };
        on_batch(launch, next_row, committed_y)?;
        first += u64::from(batch);
    }
    Ok(())
}

/// Host page and result buffers for [`run_tiled`]; both are interleaved HWC.
pub struct PageBuffers<'a> {
    pub height: u32,
    pub width: u32,
    pub input: &'a [u8],
    pub output: &'a mut [u8],
}

pub fn run_tiled<F>(
    kernel: &mut dyn KernelSession,
    tiler_slot: &mut Option<PageTiler>,
    device_id: i32,
    page_buffers: PageBuffers<'_>,
    options: TilingOptions,
    open_edge: Option<F>,
) -> Result<()>
where
    F: FnMut(&dyn KernelSession) -> Result<Box<dyn KernelSession>>,
{
    let PageBuffers {
        height,
        width,
        input,
        output,
    } = page_buffers;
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

    // The check above bounds the page, tile, batch and scale, so these fit the
    // kernels' `int` arguments; the batch and tile size are positive.
    let height_i: i32 = narrow(height, "GPU tiling page height")?;
    let width_i: i32 = narrow(width, "GPU tiling page width")?;
    let tile_i: i32 = narrow(options.tile_size, "GPU tiling tile size")?;
    let batch_i: i32 = narrow(options.batch_size, "GPU tiling batch size")?;
    let overlap_i: i32 = narrow(overlap, "GPU tiling overlap")?;
    let context_i: i32 = narrow(model.context, "GPU tiling context")?;
    let scale_i: i32 = narrow(model.scale, "GPU tiling scale")?;

    let plan = plan_tiles(
        &PlanTilesInput {
            channels,
            constraints,
            height: height_i,
            width: width_i,
            tile: tile_i,
            batch: batch_i,
            overlap: overlap_i,
            context: context_i,
            scale: scale_i,
            variable,
            even,
            align_even: options.layout == TileLayout::Even,
        },
        |s| {
            kernel
                .describe(s)
                .map_err(|e| umzi_common::CommonError::InvalidInput(e.to_string()))
        },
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
    let channels_i: i32 = narrow(channels, "GPU tiling channel count")?;
    let output_channels_i: i32 = narrow(output_channels, "GPU tiling channel count")?;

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

    let out_width = width_i * scale_i;
    let out_height = height_i * scale_i;
    let num_pixels = checked_mul(
        narrow(out_width, "GPU tiling output width")?,
        narrow(out_height, "GPU tiling output height")?,
    )?;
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

    let tile_h = group_dim(&plan.groups[0], 2)?;
    let tile_w = group_dim(&plan.groups[0], 3)?;
    let core_h = (if even { tile_h } else { tile_i }) - 2 * context_i;
    let step_y = 1.max(core_h - overlap_i);
    let core_w = (if even { tile_w } else { tile_i }) - 2 * context_i;
    let step_x = 1.max(core_w - overlap_i);
    let output_step = step_y * scale_i;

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
                .map(|g| g.shape.dimensions[0])
                .max()
                .unwrap_or(1);
            let max_batch: i32 = narrow(max_batch, "GPU tiling batch size")?;
            let tile_out_h = core_h * scale_i;
            let max_batch_rows = if max_batch > 1 {
                1 + (max_batch - 2) / plan.columns
            } else {
                0
            };
            let strip_rows =
                i64::from(max_batch_rows) * i64::from(output_step) + i64::from(tile_out_h);
            strip_h = narrow(
                i64::from(out_height).min(strip_rows),
                "GPU tiling strip height",
            )?;
        } else {
            let mut b_start = 0usize;
            while b_start < plan.groups.len() {
                let mut b_end = b_start + 1;
                while b_end < plan.groups.len()
                    && plan.groups[b_end].row == plan.groups[b_start].row
                {
                    b_end += 1;
                }
                let band_tile_h = group_dim(&plan.groups[b_start], 2)?;
                let band_out_h = (band_tile_h - 2 * context_i) * scale_i;
                if b_end - b_start == 1 {
                    let g = &plan.groups[b_start];
                    let g_batch = group_dim(g, 0)?;
                    let max_batch_rows = (g_batch - 1 + g.columns - 1) / g.columns;
                    strip_h =
                        strip_h.max(out_height.min(max_batch_rows * output_step + band_out_h));
                } else {
                    let mut chunk_rows = 1i32;
                    for g in &plan.groups[b_start..b_end] {
                        let g_batch = group_dim(g, 0)?;
                        let g_rows = (g_batch + g.columns - 1) / g.columns;
                        chunk_rows = chunk_rows.max(g_rows);
                    }
                    let b0 = group_dim(&plan.groups[b_start], 0)?;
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
        width: width_i,
        height: height_i,
        input_channels: channels_i,
        output_channels: output_channels_i,
        tile_h: 0,
        tile_w: 0,
        batch: 0,
        overlap: overlap_i,
        context: context_i,
        scale: scale_i,
        step_x,
        step_y,
        columns: 0,
        rows: 0,
        background: narrow(options.background, "GPU tiling background")?,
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

    let tiler = match tiler_slot {
        Some(tiler) => tiler,
        None => tiler_slot.insert(PageTiler::new(device_id)?),
    };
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
        checked_mul(
            narrow(out_width, "GPU tiling output width")?,
            narrow(grid.strip_height, "GPU tiling strip height")?,
        )?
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
    let base = arena.as_ptr();

    let mut host = if raw {
        PinnedBuffer::alloc(host_size)?
    } else {
        tiler.take_staging(host_size)?
    };
    host.as_mut_slice()[..source_size].copy_from_slice(&input[..source_size]);

    let launch = PageLaunch {
        stream: tiler.stream.raw(),
        extract_fn: tiler.extract,
        copy_fn: tiler.copy,
        blend_fn: tiler.blend,
        finish_strip_fn: tiler.finish_strip,
        page: base + page_offset as u64,
        tile_input: base + input_offset as u64,
        tile_output: base + output_offset as u64,
        sums: base + sums_offset as u64,
        weights: base + weights_offset as u64,
        destination: base + result_offset as u64,
        out_height,
        out_width,
        check_strip: ring_strip,
    };
    let sizes = PageSizes {
        source: source_size,
        result: result_size,
        pixels: num_pixels,
        accum_values,
        accum_pixels,
    };
    let run = PageRun {
        kernel,
        tiler: &mut *tiler,
        open_edge,
        plan: &plan,
        launch,
        tile_out_h: core_h * scale_i,
        output_step,
        flush_edges,
        committed_y: 0,
    }
    .run(&mut host, &mut grid, sizes, sequential);

    if run.is_err() {
        // Copies may still be in flight; wait before `host` is reused or freed.
        let _ = tiler.stream.synchronize();
    } else {
        output[..result_size].copy_from_slice(&host.as_slice()[..result_size]);
    }
    if !raw {
        tiler.staging = host;
    }
    run
}

/// Host-side byte and element counts for one page.
struct PageSizes {
    source: usize,
    result: usize,
    pixels: usize,
    accum_values: usize,
    accum_pixels: usize,
}

/// One page in flight: the sessions that run its tiles, where their batches go,
/// and how far the output has been normalized. The three ways of walking the
/// tile plan below share it.
struct PageRun<'a, F> {
    kernel: &'a mut dyn KernelSession,
    tiler: &'a mut PageTiler,
    open_edge: Option<F>,
    plan: &'a TilePlan,
    launch: PageLaunch,
    /// Output height of one tile's core, and the output rows between tile rows.
    tile_out_h: i32,
    output_step: i32,
    flush_edges: bool,
    committed_y: i32,
}

impl<F> PageRun<'_, F>
where
    F: FnMut(&dyn KernelSession) -> Result<Box<dyn KernelSession>>,
{
    /// Uploads the page from `host`, runs every tile, and downloads the result
    /// into `host`, returning once the download has finished.
    fn run(
        mut self,
        host: &mut PinnedBuffer,
        grid: &mut TileGrid,
        sizes: PageSizes,
        sequential: bool,
    ) -> Result<()> {
        let PageLaunch {
            stream,
            page,
            sums,
            weights,
            destination,
            ..
        } = self.launch;
        memcpy_h_to_d_async(page, &host.as_slice()[..sizes.source], stream)
            .map_err(|e| e.with_operation("Upload input page"))?;
        if grid.overlap != 0 {
            memset_d32_async(sums, 0, sizes.accum_values, stream)?;
            memset_d32_async(weights, 0, sizes.accum_pixels, stream)?;
        }

        if !self.launch.check_strip {
            self.run_whole_page(grid, sizes.pixels)?;
        } else if sequential {
            self.run_sequential_strips(grid)?;
        } else {
            self.run_banded_strips(grid)?;
        }

        memcpy_d_to_h_async(
            &mut host.as_mut_slice()[..sizes.result],
            destination,
            stream,
        )
        .map_err(|e| e.with_operation("Download result page"))?;
        self.tiler.stream.synchronize()?;
        Ok(())
    }

    /// Runs `tiles` of `group`. The first group runs on the base kernel; every
    /// other group shape runs on a cached edge session.
    fn submit(
        &mut self,
        base: bool,
        group: &TileGroup,
        grid: TileGrid,
        tiles: Range<u64>,
        on_batch: &mut dyn FnMut(&PageLaunch, i32, &mut i32) -> Result<()>,
    ) -> Result<()> {
        let model: &mut dyn KernelSession = if base {
            &mut *self.kernel
        } else {
            let open_edge = self
                .open_edge
                .as_mut()
                .expect("a tile plan with several group shapes needs an edge-session opener");
            self.tiler
                .edge_runner(&*self.kernel, group.shape, open_edge)?
        };
        submit_range(
            model,
            &self.launch,
            group,
            grid,
            tiles,
            on_batch,
            &mut self.committed_y,
        )
    }

    /// Without a ring strip: runs every group, then normalizes the whole page.
    fn run_whole_page(&mut self, grid: &mut TileGrid, pixels: usize) -> Result<()> {
        let plan = self.plan;
        for (i, group) in plan.groups.iter().enumerate() {
            grid.select(group)?;
            let tiles = group.first..grid.group_end(group)?;
            self.submit(i == 0, group, *grid, tiles, &mut |_, _, _| Ok(()))?;
        }
        if grid.overlap != 0 {
            let PageLaunch {
                stream,
                mut sums,
                mut weights,
                mut destination,
                ..
            } = self.launch;
            launch_1d(
                self.tiler.finish,
                stream,
                pixels,
                &mut [
                    (grid as *mut TileGrid).cast(),
                    (&mut sums as *mut CUdeviceptr).cast(),
                    (&mut weights as *mut CUdeviceptr).cast(),
                    (&mut destination as *mut CUdeviceptr).cast(),
                ],
                1,
            )?;
        }
        Ok(())
    }

    /// Ring strip with one band: normalizes output rows as soon as no later
    /// batch can blend into them.
    fn run_sequential_strips(&mut self, grid: &mut TileGrid) -> Result<()> {
        let plan = self.plan;
        let out_height = self.launch.out_height;
        let (tile_out_h, output_step, flush_edges) =
            (self.tile_out_h, self.output_step, self.flush_edges);
        let even_scale = if grid.even != 0 { grid.scale } else { 0 };
        let row_start = |row: i32| -> i32 {
            tile_origin(
                row,
                plan.rows,
                out_height,
                tile_out_h,
                output_step,
                flush_edges,
                even_scale,
            )
        };
        for (i, group) in plan.groups.iter().enumerate() {
            grid.select(group)?;
            let selected = *grid;
            let columns = selected.column_count()?;
            let next_group_first = plan.groups.get(i + 1).map(|g| g.first);
            let mut on_batch = |launch: &PageLaunch, next_row: i32, committed_y: &mut i32| {
                let ready = if next_row >= 0 {
                    row_start(next_row)
                } else if let Some(nf) = next_group_first {
                    row_start(narrow(nf / columns, "GPU tiling tile row")?)
                } else {
                    out_height
                };
                flush_rows(launch, selected, ready, committed_y)
            };
            let tiles = group.first..selected.group_end(group)?;
            self.submit(i == 0, group, selected, tiles, &mut on_batch)?;
        }
        Ok(())
    }

    /// Ring strip with several bands of group shapes: runs each band chunk by
    /// chunk and normalizes rows as each chunk finishes.
    fn run_banded_strips(&mut self, grid: &mut TileGrid) -> Result<()> {
        let plan = self.plan;
        let out_height = self.launch.out_height;
        let output_step = self.output_step;
        let mut b_start = 0usize;
        while b_start < plan.groups.len() {
            let mut b_end = b_start + 1;
            while b_end < plan.groups.len() && plan.groups[b_end].row == plan.groups[b_start].row {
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
                grid.select(group)?;
                let selected = *grid;
                let mut on_batch = |launch: &PageLaunch, next_row: i32, committed_y: &mut i32| {
                    let target_y = if next_row >= 0 {
                        (band_row + next_row) * output_step
                    } else {
                        next_band_y
                    };
                    flush_rows(launch, selected, target_y, committed_y)
                };
                let tiles = group.first..selected.group_end(group)?;
                self.submit(b_start == 0, group, selected, tiles, &mut on_batch)?;
            } else {
                let mut chunk_rows = 1i32;
                for g in &plan.groups[b_start..b_end] {
                    let g_batch = group_dim(g, 0)?;
                    let g_rows = (g_batch + g.columns - 1) / g.columns;
                    chunk_rows = chunk_rows.max(g_rows);
                }
                let b0 = group_dim(&plan.groups[b_start], 0)?;
                let c0 = plan.groups[b_start].columns;
                let cycle = b0 / gcd(b0, c0);
                if cycle <= 4 {
                    chunk_rows = chunk_rows.max(cycle);
                }
                let mut r = 0i32;
                while r < band_rows {
                    let r_end = band_rows.min(r + chunk_rows);
                    for (gi, group) in (b_start..b_end).zip(&plan.groups[b_start..b_end]) {
                        grid.select(group)?;
                        let columns = grid.column_count()?;
                        let begin_idx = narrow::<_, u64>(r, "GPU tiling tile row")? * columns;
                        let end_idx = narrow::<_, u64>(r_end, "GPU tiling tile row")? * columns;
                        self.submit(gi == 0, group, *grid, begin_idx..end_idx, &mut |_, _, _| {
                            Ok(())
                        })?;
                    }
                    let ready_y = if r_end < band_rows {
                        (band_row + r_end) * output_step
                    } else {
                        next_band_y
                    };
                    flush_rows(&self.launch, *grid, ready_y, &mut self.committed_y)?;
                    r += chunk_rows;
                }
            }
            b_start = b_end;
        }
        Ok(())
    }
}
