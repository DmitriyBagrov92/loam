using Unity.Collections;
using Unity.Mathematics;

namespace Loam
{
    /// <summary>
    /// Constrained relaxation of Surface Nets vertices (Gibson 1998), shared by <see cref="SurfaceNetsJob"/> and
    /// <see cref="SurfaceNetsMesher"/>. Plain Surface Nets puts each vertex at the average of its cell's edge crossings, so
    /// any fold in the ground — the lip of a dug hole, the seam between two scoops, a terrace on a heap — becomes a crease
    /// one 0.5 m cell wide: dug holes looked cut with a knife. Here every vertex is pulled toward the average of its
    /// neighbours a few times, kept near its own cell: folds round off over a couple of cells, flat and evenly sloped
    /// ground stays where it is, and the voxels (gameplay, volumes, turf) are untouched.
    /// Deterministic per cell: chunks compute a padded region, so the seams between chunks stay closed.
    /// The cells of the field's outer ring are pinned to the field boundary (see <see cref="BorderVertex"/>).
    /// </summary>
    public static class SurfaceRelax
    {
        /// <summary>Jacobi passes (also the padding, in cells, around the chunk). Folds spread over ~√passes cells. Each pass widens the area a voxel edit remeshes by a cell (a host re-meshes that far round an edit).</summary>
        public const int Iterations = 6;

        /// <summary>How far each pass moves a vertex toward its neighbours' average.</summary>
        public const float Rate = 0.8f;

        /// <summary>
        /// How far a vertex may leave its own cell (cells). Gibson keeps it inside the cell, which only chamfers a fold;
        /// the slack lets the lip of a hole round over ~1 m. The voxels stay authoritative (the mesh drifts ≤ 0.37 m).
        /// </summary>
        public const float Slack = 0.75f;

        /// <summary>
        /// Share of the smoothing allowed outward (out of the ground). Convex folds — the lip of a hole, the ridge between
        /// two scoops — round fully (vertices sink into the ground); concave ones — a fresh scoop's dent, the foot of a wall —
        /// only a little, so each scoop still leaves a visible dent and the mesh never floats above dug ground.
        /// </summary>
        public const float ConcaveShare = 0.05f;

        private const float Threshold = VoxelGrid.Iso - 0.5f;

        /// <summary>
        /// Two neighbouring vertices whose normals are a right angle or more apart (cosine) lie on two sides of a bit of
        /// ground a cell thin — a crust, a lip, a crumb, a spike — or of a crack: each is held on its side of the face
        /// between their cells. (The fold of a dug hole's lip turns 45° from a cell to the next: it still rounds.)
        /// </summary>
        private const float Apart = 0f;

        /// <summary>
        /// Two vertices whose normals are more than 120° apart (cosine) face away from each other — the top and the
        /// underside of a crust or a ledge: they are not smoothed toward each other, and held apart two cells off too.
        /// </summary>
        private const float Opposed = -0.5f;

        /// <summary>
        /// A vertex of thin ground is held on its side of it: it never crosses the cell face it shares with a neighbour on
        /// the ground's other side (<see cref="Apart"/>), nor the middle of the cell between it and one facing away from it
        /// two cells off (<see cref="Opposed"/>), and it is not smoothed toward one facing away from it. Smoothed toward each
        /// other and let into each other's cells by <see cref="Slack"/>, the top and the underside of a crust a cell thick
        /// crossed: the crust was drawn inside out over most of it, its underside over its top (1 452 of 54 705 rays falling
        /// on such a crust met a face from behind first), and what lay on it was pushed down into the ground — a find on
        /// a crater's freshly settled floor went in and out of it every physics step. The sides held are packed into w
        /// (<see cref="Hold"/>).
        /// </summary>
        private static int Holds(NativeArray<int> slot, NativeArray<int> neighbours, NativeList<float3> normals, int v, int3 l, int ps,
            out float3 lo, out float3 hi)
        {
            lo = -Slack;
            hi = 1f + Slack;
            var code = 0;
            var i = (l.y * ps + l.z) * ps + l.x;
            for (var j = 0; j < 6; j++)
            {
                var o = neighbours[v * 6 + j];
                var held = 0;
                if (o >= 0)
                {
                    var dot = math.dot(normals[v], normals[o]);
                    if (dot >= Apart) continue;
                    if (dot < Opposed) neighbours[v * 6 + j] = -1; // (not smoothed toward the other side)
                    held = 1;
                }
                else
                {
                    var axis = j >> 1;
                    var step = (j & 1) == 0 ? -2 : 2;
                    var at = l[axis] + step;
                    if (at < 0 || at >= ps) continue;
                    var far = slot[i + step * (axis == 0 ? 1 : axis == 1 ? ps * ps : ps)];
                    if (far < 0 || math.dot(normals[v], normals[far]) >= Opposed) continue;
                    held = 2;
                }

                code |= held << (2 * j);
                var reach = held == 1 ? 0f : 0.5f;
                if ((j & 1) == 0) lo[j >> 1] = -reach;
                else hi[j >> 1] = 1f + reach;
            }

            return code;
        }

        /// <summary>
        /// The most vertices a piece of the surface joined to nothing else may have and not be drawn: a speck of ground in
        /// the air — a crumb a blast left, soil falling back — or a bubble of air in the ground, of up to about four samples
        /// (one has 8, a row of four 20; a lump two samples each way, 26, is drawn). Smoothed — each vertex toward its
        /// neighbours, all on one small closed surface, nothing holding them apart — such a piece shrinks to a point or a
        /// needle, and the detail and the 6 mm a drawn vertex is kept to crumple it: faces facing every way, some inside
        /// out. A find falling 10–40 cm past one was taken for 10–50 cm deep in the ground and held in the air there.
        /// Not drawn, it has no faces for what lies on the ground as it is drawn to meet; its density is untouched (and
        /// where no face is near, the density still stands for the ground).
        /// </summary>
        public const int Speck = 20;

        /// <summary>
        /// Which vertices are on a speck (<see cref="Speck"/>): a piece of the surface — vertices the mesh joins
        /// (<paramref name="joined"/>) — of at most <see cref="Speck"/> vertices, all inside the region (one that reaches
        /// its edge is not seen whole here; a speck never does: the region reaches <see cref="Iterations"/> cells round
        /// the chunk's, so every chunk that draws a vertex of it sees it whole and leaves it out alike).
        /// </summary>
        private static NativeArray<bool> Specks(NativeArray<int> neighbours, NativeArray<byte> joined, NativeList<int3> cells, int ps)
        {
            var n = cells.Length;
            var specks = new NativeArray<bool>(n, Allocator.Temp);
            var seen = new NativeArray<bool>(n, Allocator.Temp);
            var piece = new NativeList<int>(64, Allocator.Temp);
            for (var s = 0; s < n; s++)
            {
                if (seen[s]) continue;
                seen[s] = true;
                piece.Clear();
                piece.Add(s);
                var cut = false;
                for (var h = 0; h < piece.Length; h++)
                {
                    var v = piece[h];
                    var l = cells[v];
                    if (math.any(l == 0) || math.any(l == ps - 1)) cut = true;
                    for (var j = 0; j < 6; j++)
                    {
                        if ((joined[v] & (1 << j)) == 0) continue;
                        var o = neighbours[v * 6 + j];
                        if (seen[o]) continue;
                        seen[o] = true;
                        piece.Add(o);
                    }
                }

                if (!cut && piece.Length <= Speck)
                    for (var h = 0; h < piece.Length; h++)
                        specks[piece[h]] = true;
            }

            seen.Dispose();
            piece.Dispose();
            return specks;
        }

        /// <summary>
        /// Whether the mesh joins the vertex of a cell (<paramref name="corners"/>: which of its eight corners are solid) to
        /// the one beside it across its side <paramref name="j"/> (−x, +x, −y, +y, −z, +z): a quad does where an edge of the
        /// face between them crosses the iso level — its four corners not all on one side of it. Where they are, the two lie on two sheets of the surface (a
        /// speck of ground and the crater wall a cell off, the two sides of a crack or of a thin wall): the pieces of the
        /// surface are made of joined vertices (<see cref="Specks"/>).
        /// </summary>
        private static bool Joined(int corners, int j)
        {
            var axis = j >> 1;
            var side = axis == 0 ? 0x55 : axis == 1 ? 0x33 : 0x0F; // (the corners of the cell's low face across the axis)
            if ((j & 1) != 0) side <<= 1 << axis; // (its high face)
            var face = corners & side;
            return face != 0 && face != side;
        }

        /// <summary>
        /// A vertex of cell <paramref name="c"/> (<paramref name="p"/>, grid units) moved off its relaxed place — by
        /// <see cref="TerrainDetail"/> — kept on its side of thin ground as the relaxation keeps it (<paramref name="w"/>: the
        /// cell's w from <see cref="Vertices"/>).
        /// </summary>
        public static float3 Hold(float3 p, int3 c, float w)
        {
            var code = (int)w - 1;
            if (code <= 0) return p;
            var q = p - c;
            for (var j = 0; j < 6; j++)
            {
                var held = (code >> (2 * j)) & 3;
                if (held == 0) continue;
                var reach = held == 1 ? 0f : 0.5f;
                if ((j & 1) == 0) q[j >> 1] = math.max(q[j >> 1], -reach);
                else q[j >> 1] = math.min(q[j >> 1], 1f + reach);
            }

            return c + q;
        }

        /// <summary>Whether the samples x0 … x1 of four rows are all ground, or all air.</summary>
        private static bool Plain(NativeArray<byte> density, int r00, int r10, int r01, int r11, int x0, int x1)
        {
            int all = 255, any = 0;
            for (var x = x0; x <= x1; x++)
            {
                int a = density[r00 + x], b = density[r10 + x], c = density[r01 + x], d = density[r11 + x];
                all &= a & b & c & d;
                any |= a | b | c | d;
            }

            return (all & 128) != 0 || (any & 128) == 0; // (VoxelGrid.Iso is 128: the top bit says which)
        }

        /// <summary>
        /// Relaxed vertex offsets for the cells (c0 - 1 .. c0 + size - 1)³, indexed ((y * span + z) * span + x) with
        /// span = size + 1: xyz = position relative to the cell's minimum corner, w ≥ 1 where the cell has a vertex (1 + the
        /// sides of thin ground it is held on: pass it to <see cref="Hold"/>); w = 0 where it has none — no surface crosses
        /// it, or the piece of surface its vertex is on is a speck, not drawn (<see cref="Speck"/>).
        /// </summary>
        public static void Vertices(NativeArray<byte> density, int sizeX, int sizeY, int sizeZ, int3 c0, int size,
            NativeArray<float4> output)
        {
            const int k = Iterations;
            var span = size + 1;
            var ps = span + 2 * k;
            var p0 = c0 - (1 + k);

            // Sparse: only cells the surface crosses (a sheet a couple of cells thick) take part.
            var slot = new NativeArray<int>(ps * ps * ps, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
            var cells = new NativeList<int3>(4096, Allocator.Temp);
            var a = new NativeList<float3>(4096, Allocator.Temp);
            var normals = new NativeList<float3>(4096, Allocator.Temp);
            var pinned = new NativeList<bool>(4096, Allocator.Temp);
            var solid = new NativeList<byte>(4096, Allocator.Temp); // (which of its corners are solid)
            for (var ly = 0; ly < ps; ly++)
            for (var lz = 0; lz < ps; lz++)
            {
                // A row of cells along x: each shares its low face's four corners with the cell before it, so a cell
                // the surface does not cross (most) is told by four samples, not eight.
                int cy = p0.y + ly, cz = p0.z + lz;
                var row = (ly * ps + lz) * ps;
                var inside = cy >= 0 && cz >= 0 && cy <= sizeY - 2 && cz <= sizeZ - 2;
                int r00 = (cy * sizeZ + cz) * sizeX, r10 = r00 + sizeZ * sizeX, r01 = r00 + sizeX, r11 = r10 + sizeX;
                var before = -1;
                // Four rows of samples all ground or all air (most are, under the ground and over it): no surface along it.
                if (!inside || Plain(density, r00, r10, r01, r11, math.max(p0.x, 0), math.min(p0.x + ps, sizeX - 1)))
                {
                    for (var lx = 0; lx < ps; lx++) slot[row + lx] = -1;
                    continue;
                }

                for (var lx = 0; lx < ps; lx++)
                {
                    var i = row + lx;
                    slot[i] = -1;
                    var cx = p0.x + lx;
                    if (!inside || cx < 0 || cx > sizeX - 2) continue;
                    if (before < 0) before = FaceSolid(density, r00, r10, r01, r11, cx);
                    var after = FaceSolid(density, r00, r10, r01, r11, cx + 1);
                    var same = before == after && (after == 0 || after == 15);
                    before = after;
                    if (same) continue;
                    var c = new int3(cx, cy, cz);
                    var raw = Raw(density, sizeX, sizeZ, c, out var normal, out var corners);
                    if (raw.w == 0f) continue;
                    var pin = BorderSides(c.x, c.z, sizeX, sizeZ);
                    slot[i] = cells.Length;
                    cells.Add(new int3(lx, ly, lz));
                    a.Add(pin != 0 ? BorderVertex(density, sizeX, sizeY, sizeZ, c, pin, raw.xyz) : raw.xyz);
                    normals.Add(normal);
                    pinned.Add(pin != 0);
                    solid.Add((byte)corners);
                }
            }

            var n = cells.Length;
            var neighbours = new NativeArray<int>(n * 6, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
            for (var v = 0; v < n; v++)
            {
                var l = cells[v];
                var i = (l.y * ps + l.z) * ps + l.x;
                neighbours[v * 6 + 0] = l.x > 0 ? slot[i - 1] : -1;
                neighbours[v * 6 + 1] = l.x < ps - 1 ? slot[i + 1] : -1;
                neighbours[v * 6 + 2] = l.y > 0 ? slot[i - ps * ps] : -1;
                neighbours[v * 6 + 3] = l.y < ps - 1 ? slot[i + ps * ps] : -1;
                neighbours[v * 6 + 4] = l.z > 0 ? slot[i - ps] : -1;
                neighbours[v * 6 + 5] = l.z < ps - 1 ? slot[i + ps] : -1;
            }

            // Which of them the mesh joins it to (a quad has both), and the pieces of the surface they make.
            var joined = new NativeArray<byte>(n, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
            for (var v = 0; v < n; v++)
            {
                var m = 0;
                for (var j = 0; j < 6; j++)
                    if (neighbours[v * 6 + j] >= 0 && Joined(solid[v], j))
                        m |= 1 << j;
                joined[v] = (byte)m;
            }

            var specks = Specks(neighbours, joined, cells, ps);

            // How many cells off the chunk's own (and the layer before them) each vertex lies: pass it (0 … k − 1) moves only
            // those within k − 1 − it — what the chunk's own vertices still take from after it (a pass reaches a cell).
            var off = new NativeArray<byte>(n, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
            for (var v = 0; v < n; v++)
                off[v] = (byte)math.cmax(math.max(math.max(k - cells[v], cells[v] - (k + span - 1)), 0));

            var lows = new NativeArray<float3>(n, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
            var highs = new NativeArray<float3>(n, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
            var codes = new NativeArray<int>(n, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
            for (var v = 0; v < n; v++)
            {
                if (off[v] >= k) continue; // (never moved: only read)
                codes[v] = Holds(slot, neighbours, normals, v, cells[v], ps, out var lo, out var hi);
                lows[v] = lo;
                highs[v] = hi;
            }


            var scratch = new NativeArray<float3>(n, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
            var pa = a.AsArray();
            var b = scratch;
            for (var it = 0; it < k; it++)
            {
                var reach = k - 1 - it;
                for (var v = 0; v < n; v++)
                {
                    if (off[v] > reach) continue;
                    var sum = float3.zero;
                    var count = 0;
                    for (var j = 0; j < 6; j++)
                    {
                        var o = neighbours[v * 6 + j];
                        if (o < 0) continue;
                        sum += Offset(j) + pa[o];
                        count++;
                    }

                    var p = pa[v];
                    if (count == 0 || pinned[v]) // the field's rim never moves: the ground outside is built to it
                    {
                        b[v] = p;
                        continue;
                    }

                    var move = Rate * (sum / count - p);
                    var outward = math.dot(move, normals[v]);
                    if (outward > 0f) move -= normals[v] * (outward * (1f - ConcaveShare));
                    b[v] = math.clamp(p + move, lows[v], highs[v]);
                }

                (pa, b) = (b, pa);
            }

            for (var i = 0; i < output.Length; i++) output[i] = float4.zero;
            for (var v = 0; v < n; v++)
            {
                var l = cells[v] - k;
                if (l.x < 0 || l.y < 0 || l.z < 0 || l.x >= span || l.y >= span || l.z >= span || specks[v]) continue;
                output[(l.y * span + l.z) * span + l.x] = new float4(pa[v], 1f + codes[v]);
            }

            slot.Dispose();
            cells.Dispose();
            a.Dispose();
            normals.Dispose();
            pinned.Dispose();
            neighbours.Dispose();
            solid.Dispose();
            off.Dispose();
            joined.Dispose();
            specks.Dispose();
            lows.Dispose();
            highs.Dispose();
            codes.Dispose();
            scratch.Dispose();
        }

        /// <summary>True for the cells of the field's outer ring: their vertices are the mesh's rim (see <see cref="BorderVertex"/>).</summary>
        public static bool OnBorder(int cx, int cz, int sizeX, int sizeZ) => BorderSides(cx, cz, sizeX, sizeZ) != 0;

        /// <summary>How far the rim's flange reaches out of the field, and how far it drops (cells).</summary>
        public const float FlangeOut = 1f, FlangeDrop = 0.5f;

        /// <summary>
        /// From a rim vertex to its flange vertex (cells); zero for cells off the border. The meshers turn the rim down and
        /// out of the field with it — a strip that dives under the static ground outside, so the two surfaces cross instead
        /// of merely touching: no slit between them from any angle, and the outer ground never has to reach into the field.
        /// </summary>
        public static float3 BorderFlange(int cx, int cz, int sizeX, int sizeZ)
        {
            var sides = BorderSides(cx, cz, sizeX, sizeZ);
            if (sides == 0) return float3.zero;
            return new float3(
                (((sides & 2) != 0 ? 1f : 0f) - ((sides & 1) != 0 ? 1f : 0f)) * FlangeOut, -FlangeDrop,
                (((sides & 8) != 0 ? 1f : 0f) - ((sides & 4) != 0 ? 1f : 0f)) * FlangeOut);
        }

        /// <summary>Which field boundaries a cell touches: 1 = x min, 2 = x max, 4 = z min, 8 = z max.</summary>
        private static int BorderSides(int cx, int cz, int sizeX, int sizeZ) =>
            (cx == 0 ? 1 : 0) | (cx == sizeX - 2 ? 2 : 0) | (cz == 0 ? 4 : 0) | (cz == sizeZ - 2 ? 8 : 0);

        /// <summary>
        /// The vertex of a cell on the field's outer ring: on the boundary plane itself, at the height the border columns
        /// cross the surface (the cell's two boundary columns; at a corner, its one corner column). So the mesh ends exactly on
        /// the field boundary at the border's own height, whatever the ground inside does — the static ground outside the
        /// field is built to that line. Left inside its cell and smoothed like the rest, the rim sat ~0.3 m in from the
        /// boundary and sagged with its neighbours: the outer ground stood proud of it, a step along the whole border with
        /// the underground on its side.
        /// The height comes from the columns, not from this cell's own crossings: where the border surface lies on a cell
        /// boundary, the cell that carries the surface can have no crossing on its boundary face at all.
        /// </summary>
        private static float3 BorderVertex(NativeArray<byte> density, int sizeX, int sizeY, int sizeZ, int3 c, int sides, float3 inCell)
        {
            var p = inCell;
            var fixedX = (sides & 3) != 0;
            var fixedZ = (sides & 12) != 0;
            p.x = (sides & 1) != 0 ? 0f : (sides & 2) != 0 ? 1f : 0.5f;
            p.z = (sides & 4) != 0 ? 0f : (sides & 8) != 0 ? 1f : 0.5f;

            var sum = 0f;
            var columns = 0;
            for (var k = 0; k < 4; k++)
            {
                int ox = k & 1, oz = k >> 1;
                if (fixedX && ox != (int)p.x) continue;
                if (fixedZ && oz != (int)p.z) continue;
                if (!ColumnSurface(density, sizeX, sizeY, sizeZ, c.x + ox, c.z + oz, c.y, out var y)) continue;
                sum += y;
                columns++;
            }

            if (columns > 0) p.y = sum / columns - c.y; // else: no surface in the border columns near here, keep the cell's height
            return p;
        }

        /// <summary>Where column (x, z) crosses the surface nearest to cell row <paramref name="cy"/> (within two cells of it).</summary>
        private static bool ColumnSurface(NativeArray<byte> density, int sizeX, int sizeY, int sizeZ, int x, int z, int cy, out float y)
        {
            for (var k = 0; k < 5; k++)
            {
                var y0 = cy + ((k & 1) != 0 ? (k + 1) / 2 : -(k / 2)); // cy, cy + 1, cy - 1, cy + 2, cy - 2
                if (y0 < 0 || y0 + 1 >= sizeY) continue;
                var da = (float)density[(y0 * sizeZ + z) * sizeX + x];
                var db = (float)density[((y0 + 1) * sizeZ + z) * sizeX + x];
                if ((da >= VoxelGrid.Iso) == (db >= VoxelGrid.Iso)) continue;
                y = y0 + (Threshold - da) / (db - da);
                return true;
            }

            y = 0f;
            return false;
        }

        /// <summary>The two corners of cell edge <paramref name="e"/> (0-3 along X, 4-7 along Y, 8-11 along Z).</summary>
        private static void Edge(int e, out int ca, out int cb)
        {
            if (e < 4) { ca = e * 2; cb = ca + 1; }                                  // X edges: (0,1)(2,3)(4,5)(6,7)
            else if (e < 8) { ca = (e - 4) % 2 + ((e - 4) / 2) * 4; cb = ca + 2; }  // Y edges: (0,2)(1,3)(4,6)(5,7)
            else { ca = e - 8; cb = ca + 4; }                                        // Z edges: (0,4)(1,5)(2,6)(3,7)
        }

        private static float3 Offset(int j) =>
            j == 0 ? new float3(-1, 0, 0) : j == 1 ? new float3(1, 0, 0) : j == 2 ? new float3(0, -1, 0)
            : j == 3 ? new float3(0, 1, 0) : j == 4 ? new float3(0, 0, -1) : new float3(0, 0, 1);

        /// <summary>
        /// Plain Surface Nets vertex of a cell (average of its edge crossings), w = 0 if the surface misses it; and the
        /// outward normal (out of the ground) from the cell's corner densities.
        /// </summary>
        /// <summary>Which of the four samples at x in the rows starting at r00, r10, r01, r11 are solid (bits 0–3).</summary>
        private static int FaceSolid(NativeArray<byte> density, int r00, int r10, int r01, int r11, int x) =>
            (density[r00 + x] >= VoxelGrid.Iso ? 1 : 0) | (density[r10 + x] >= VoxelGrid.Iso ? 2 : 0) |
            (density[r01 + x] >= VoxelGrid.Iso ? 4 : 0) | (density[r11 + x] >= VoxelGrid.Iso ? 8 : 0);

        private static float4 Raw(NativeArray<byte> density, int sizeX, int sizeZ, int3 c, out float3 normal, out int mask)
        {
            normal = float3.zero;
            mask = 0;
            var d = new float4x2();
            for (var k = 0; k < 8; k++)
            {
                var v = (float)density[((c.y + ((k >> 1) & 1)) * sizeZ + c.z + ((k >> 2) & 1)) * sizeX + c.x + (k & 1)];
                d[k >> 2][k & 3] = v;
                if (v >= VoxelGrid.Iso) mask |= 1 << k;
            }

            if (mask == 0 || mask == 255) return float4.zero;
            var g = float3.zero;
            for (var k = 0; k < 8; k++) g += (Corner(k) * 2f - 1f) * d[k >> 2][k & 3];
            normal = math.lengthsq(g) > 1e-6f ? -math.normalize(g) : new float3(0, 1, 0);
            var sum = float3.zero;
            var crossings = 0;
            for (var e = 0; e < 12; e++)
            {
                Edge(e, out var ca, out var cb);
                if (((mask >> ca) & 1) == ((mask >> cb) & 1)) continue;
                var da = d[ca >> 2][ca & 3];
                var db = d[cb >> 2][cb & 3];
                var t = (Threshold - da) / (db - da);
                sum += math.lerp(Corner(ca), Corner(cb), t);
                crossings++;
            }

            return new float4(sum / crossings, 1f);
        }

        private static float3 Corner(int c) => new float3(c & 1, (c >> 1) & 1, (c >> 2) & 1);
    }
}
