use crate::model::{IoDesc, Shape};
use crate::{CommonError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum PageFormat {
    #[default]
    U8 = 0,
    Float32 = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum OverlapMethod {
    #[default]
    Centered = 0,
    Linear = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum TileLayout {
    #[default]
    Default = 0,
    Even = 1,
    FewestEven = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TilingOptions {
    pub tile_size: u32,
    pub batch_size: u32,
    pub overlap: u32,
    pub background: u32,
    pub output_format: PageFormat,
    pub overlap_method: OverlapMethod,
    pub layout: TileLayout,
}

impl Default for TilingOptions {
    fn default() -> Self {
        Self {
            tile_size: 512,
            batch_size: 1,
            overlap: 0,
            background: 255,
            output_format: PageFormat::U8,
            overlap_method: OverlapMethod::Centered,
            layout: TileLayout::Default,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TilingConstraints {
    pub alignment: i32,
    pub minimum: i32,
    pub internal_border: i32,
    pub fixed_spatial_through: i32,
}

impl Default for TilingConstraints {
    fn default() -> Self {
        Self {
            alignment: 1,
            minimum: 1,
            internal_border: 0,
            fixed_spatial_through: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileGroup {
    pub row: i32,
    pub column: i32,
    pub rows: i32,
    pub columns: i32,
    pub shape: Shape,
    pub io: IoDesc,
    pub first: u64,
    pub tiles: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TilePlan {
    pub groups: Vec<TileGroup>,
    pub rows: i32,
    pub columns: i32,
    pub pixels: f64,
    pub calls: u64,
    pub replicate: bool,
}

pub const fn tile_origin(
    index: i32,
    count: i32,
    length: i32,
    core: i32,
    step: i32,
    flush_edges: bool,
    even_scale: i32,
) -> i32 {
    if even_scale != 0 && count > 1 {
        return (((index as i64) * (((length - core) / even_scale) as i64) / ((count - 1) as i64))
            * (even_scale as i64)) as i32;
    }
    if flush_edges && index == count - 1 {
        if length > core { length - core } else { 0 }
    } else {
        index * step
    }
}

pub const fn tile_count(length: i32, overlap: i32, step: i32) -> i32 {
    if length <= overlap {
        1
    } else {
        1 + (length - overlap - 1) / step
    }
}

pub const fn align_tile(length: i64, alignment: i64) -> i64 {
    ((length + alignment - 1) / alignment) * alignment
}

pub fn even_tile_size(
    length: i32,
    count: i32,
    overlap: i32,
    context: i32,
    minimum: i32,
    maximum: i32,
    align: bool,
) -> i32 {
    let covered = i64::from(length) + i64::from(count - 1) * i64::from(overlap);
    let needed = i64::from(minimum)
        .max((covered + i64::from(count) - 1) / i64::from(count) + 2 * i64::from(context));
    if !align {
        return needed as i32;
    }
    let aligned = align_tile(needed, 16);
    if aligned <= i64::from(maximum) {
        aligned as i32
    } else {
        needed as i32
    }
}

/// Page and tiling parameters for [`plan_tiles`].
#[derive(Debug, Clone, Copy)]
pub struct PlanTilesInput {
    pub channels: u32,
    pub constraints: TilingConstraints,
    pub height: i32,
    pub width: i32,
    pub tile: i32,
    pub batch: i32,
    pub overlap: i32,
    /// Border pixels each tile reads beyond its core.
    pub context: i32,
    pub scale: i32,
    /// Allows edge groups with their own tile shapes.
    pub variable: bool,
    /// Splits the page into evenly sized tiles.
    pub even: bool,
    /// Aligns even tile sizes to the model's alignment.
    pub align_even: bool,
}

pub fn plan_tiles<F>(input: &PlanTilesInput, describe: F) -> Result<TilePlan>
where
    F: Fn(Shape) -> Result<IoDesc>,
{
    let PlanTilesInput {
        channels,
        constraints,
        height,
        width,
        tile,
        batch,
        overlap,
        context,
        scale,
        variable,
        even,
        align_even,
    } = *input;
    let core = tile - 2 * context;
    let step = core - overlap;
    let columns = tile_count(width, overlap, step);
    let rows = tile_count(height, overlap, step);

    let fixed = || -> Result<TilePlan> {
        let shape = Shape::nchw(batch as u32, channels, tile as u32, tile as u32);
        Ok(TilePlan {
            groups: vec![TileGroup {
                row: 0,
                column: 0,
                rows,
                columns,
                shape,
                io: describe(shape)?,
                first: 0,
                tiles: 0,
            }],
            rows,
            columns,
            pixels: 0.0,
            calls: 0,
            replicate: false,
        })
    };

    if !variable {
        return fixed();
    }

    if even {
        if tile < constraints.minimum {
            return Err(CommonError::InvalidInput(
                "Tile is smaller than the model's minimum spatial size".into(),
            ));
        }
        let minimum = constraints
            .minimum
            .max(tile.min(constraints.fixed_spatial_through));
        let useful = (rows as u64) * (columns as u64);
        let n = useful.min(batch as u64) as u32;
        let tile_h =
            even_tile_size(height, rows, overlap, context, minimum, tile, align_even) as u32;
        let tile_w =
            even_tile_size(width, columns, overlap, context, minimum, tile, align_even) as u32;
        let mut shape = Shape::nchw(n, channels, tile_h, tile_w);
        let mut groups = vec![TileGroup {
            row: 0,
            column: 0,
            rows,
            columns,
            shape,
            io: describe(shape)?,
            first: 0,
            tiles: 0,
        }];
        let tail = (useful % u64::from(n)) as u32;
        if tail != 0 {
            groups[0].tiles = useful - u64::from(tail);
            shape.dimensions[0] = tail;
            groups.push(TileGroup {
                row: 0,
                column: 0,
                rows,
                columns,
                shape,
                io: describe(shape)?,
                first: useful - u64::from(tail),
                tiles: u64::from(tail),
            });
        }
        return Ok(TilePlan {
            groups,
            rows,
            columns,
            pixels: 0.0,
            calls: 0,
            replicate: true,
        });
    }

    if tile <= constraints.fixed_spatial_through {
        let mut plan = fixed()?;
        let useful = (rows as u64) * (columns as u64);
        let tail = (useful % (batch as u64)) as u32;
        if tail != 0 {
            let mut last = plan.groups[0].clone();
            last.shape.dimensions[0] = tail;
            last.io = describe(last.shape)?;
            if useful == u64::from(tail) {
                plan.groups[0] = last;
            } else {
                plan.groups[0].tiles = useful - u64::from(tail);
                last.first = useful - u64::from(tail);
                last.tiles = u64::from(tail);
                plan.groups.push(last);
            }
        }
        return Ok(plan);
    }

    if tile < constraints.minimum {
        return Err(CommonError::InvalidInput(
            "Tile is smaller than the model's minimum spatial size".into(),
        ));
    }

    let bucket = 16.max(constraints.alignment);
    let tolerance = 64.min(tile / 8);
    let may_absorb = |length: i32, count: i32| -> i32 {
        i32::from(
            count > 1
                && i64::from(length) - (i64::from(count - 2) * i64::from(step) + i64::from(core))
                    <= i64::from(tolerance),
        )
    };
    #[derive(Clone, Copy)]
    struct Span {
        first: i32,
        count: i32,
        tile: i64,
    }
    let spans = |length: i32, count: i32| -> [Span; 2] {
        let needed =
            i64::from(length) - i64::from(count - 1) * i64::from(step) + 2 * i64::from(context);
        let mut tail = align_tile(
            needed.max(i64::from(constraints.minimum)),
            i64::from(bucket),
        );
        if needed <= i64::from(tile) {
            tail = tail.min(i64::from(tile));
        }
        if tail == i64::from(tile) {
            [
                Span {
                    first: 0,
                    count,
                    tile: i64::from(tile),
                },
                Span {
                    first: 0,
                    count: 0,
                    tile: 0,
                },
            ]
        } else {
            [
                Span {
                    first: 0,
                    count: count - 1,
                    tile: i64::from(tile),
                },
                Span {
                    first: count - 1,
                    count: 1,
                    tile: tail,
                },
            ]
        }
    };

    let mut best: Option<TilePlan> = match fixed() {
        Ok(mut plan) => {
            let useful = (rows as u64) * (columns as u64);
            let calls = 1 + (useful - 1) / (batch as u64);
            let padded = align_tile(
                i64::from(tile) + i64::from(constraints.internal_border),
                i64::from(constraints.alignment),
            ) as f64;
            plan.calls = calls;
            plan.pixels = ((calls * batch as u64) as f64) * padded * padded;
            Some(plan)
        }
        Err(e @ CommonError::Allocation(_)) => return Err(e),
        Err(_) => None,
    };

    let max_dy = may_absorb(height, rows);
    let max_dx = may_absorb(width, columns);
    for dy in 0..=max_dy {
        for dx in 0..=max_dx {
            let cand_rows = rows - dy;
            let cand_cols = columns - dx;
            let mut groups = Vec::with_capacity(4);
            let mut pixels = 0.0f64;
            let mut calls = 0u64;
            let mut valid = true;
            for y in spans(height, cand_rows) {
                for x in spans(width, cand_cols) {
                    if x.count == 0 || y.count == 0 {
                        continue;
                    }
                    if y.tile.max(x.tile) > i64::from(i32::MAX / scale) {
                        valid = false;
                        continue;
                    }
                    let useful = (y.count as u64) * (x.count as u64);
                    let n = useful.min(batch as u64) as u32;
                    let shape = Shape::nchw(n, channels, y.tile as u32, x.tile as u32);
                    match describe(shape) {
                        Ok(io) => {
                            groups.push(TileGroup {
                                row: y.first,
                                column: x.first,
                                rows: y.count,
                                columns: x.count,
                                shape,
                                io,
                                first: 0,
                                tiles: 0,
                            });
                        }
                        Err(e @ CommonError::Allocation(_)) => return Err(e),
                        Err(_) => {
                            valid = false;
                            continue;
                        }
                    }
                    let g_calls = 1 + (useful - 1) / u64::from(n);
                    let padded_h = align_tile(
                        y.tile + i64::from(constraints.internal_border),
                        i64::from(constraints.alignment),
                    ) as f64;
                    let padded_w = align_tile(
                        x.tile + i64::from(constraints.internal_border),
                        i64::from(constraints.alignment),
                    ) as f64;
                    pixels += ((g_calls * u64::from(n)) as f64) * padded_h * padded_w;
                    calls += g_calls;
                }
            }
            if valid {
                let better = match &best {
                    None => true,
                    Some(prev) => {
                        (pixels, calls, groups.len()) < (prev.pixels, prev.calls, prev.groups.len())
                    }
                };
                if better {
                    best = Some(TilePlan {
                        groups,
                        rows: cand_rows,
                        columns: cand_cols,
                        pixels,
                        calls,
                        replicate: true,
                    });
                }
            }
        }
    }

    let mut chosen = best.ok_or_else(|| {
        CommonError::InvalidInput("No variable tile layout fits the model's input limits".into())
    })?;
    chosen.replicate = true;
    Ok(chosen)
}
