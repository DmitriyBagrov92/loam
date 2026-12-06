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
        /// Relaxed vertex offsets for the cells (c0 - 1 .. c0 + size - 1)³, indexed ((y * span + z) * span + x) with
        /// span = size + 1: xyz = position relative to the cell's minimum corner, w = 1 where the cell has a vertex.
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
            for (var ly = 0; ly < ps; ly++)
            for (var lz = 0; lz < ps; lz++)
            for (var lx = 0; lx < ps; lx++)
            {
                var i = (ly * ps + lz) * ps + lx;
                slot[i] = -1;
                var c = p0 + new int3(lx, ly, lz);
                if (c.x < 0 || c.y < 0 || c.z < 0 || c.x > sizeX - 2 || c.y > sizeY - 2 || c.z > sizeZ - 2) continue;
                var raw = Raw(density, sizeX, sizeZ, c, out var normal);
                if (raw.w == 0f) continue;
                var pin = BorderSides(c.x, c.z, sizeX, sizeZ);
                slot[i] = cells.Length;
                cells.Add(new int3(lx, ly, lz));
                a.Add(pin != 0 ? BorderVertex(density, sizeX, sizeY, sizeZ, c, pin, raw.xyz) : raw.xyz);
                normals.Add(normal);
                pinned.Add(pin != 0);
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

            var scratch = new NativeArray<float3>(n, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
            var pa = a.AsArray();
            var b = scratch;
            for (var it = 0; it < k; it++)
            {
                for (var v = 0; v < n; v++)
                {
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
                    b[v] = math.clamp(p + move, -Slack, 1f + Slack);
                }

                (pa, b) = (b, pa);
            }

            for (var i = 0; i < output.Length; i++) output[i] = float4.zero;
            for (var v = 0; v < n; v++)
            {
                var l = cells[v] - k;
                if (l.x < 0 || l.y < 0 || l.z < 0 || l.x >= span || l.y >= span || l.z >= span) continue;
                output[(l.y * span + l.z) * span + l.x] = new float4(pa[v], 1f);
            }

            slot.Dispose();
            cells.Dispose();
            a.Dispose();
            normals.Dispose();
            pinned.Dispose();
            neighbours.Dispose();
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
        private static float4 Raw(NativeArray<byte> density, int sizeX, int sizeZ, int3 c, out float3 normal)
        {
            normal = float3.zero;
            var mask = 0;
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
