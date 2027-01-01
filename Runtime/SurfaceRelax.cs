using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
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
    /// <para>
    /// A chunk's region is some 24 000 cells and the surface crosses a few hundred of them: which, is told a row of cells at a
    /// time, a bit a sample (<see cref="Sheet"/>), and what follows works on those alone, four numbers at a time and without
    /// asking where nothing is to be asked (a neighbour that is not there has a stand-in that adds nothing). The sums are
    /// the plain ones in their plain order: to the last bit what they come to cell by cell (Loam's tests hold them to that), in half the time.
    /// </para>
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
        private static unsafe int Holds(in Region g, in Row row, int v, out float4 lo, out float4 hi, out int count)
        {
            lo = new float4(-Slack, -Slack, -Slack, 0f);
            hi = new float4(1f + Slack, 1f + Slack, 1f + Slack, 0f);
            count = 0;
            var code = 0;
            var x = g.Across[v];
            var normal = g.Normals[v];
            var near = g.Near + v * 6;
            for (var j = 0; j < 6; j++)
            {
                var o = near[j];
                int held;
                if (o < g.Count)
                {
                    var dot = math.csum(normal * g.Normals[o]);
                    if (dot < Opposed) near[j] = g.Count + j; // (not smoothed toward the other side)
                    else count++;
                    if (dot >= Apart) continue;
                    held = 1;
                }
                else
                {
                    var far = g.TwoOff(row, x, j);
                    if (far < 0 || math.csum(normal * g.Normals[far]) >= Opposed) continue;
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
        /// (<see cref="Joined"/>) — of at most <see cref="Speck"/> vertices, all inside the region (one that reaches
        /// its edge is not seen whole here; a speck never does: the region reaches <see cref="Iterations"/> cells round
        /// the chunk's, so every chunk that draws a vertex of it sees it whole and leaves it out alike). Each vertex's
        /// piece (<paramref name="piece"/>, given with the region's edge marked <see cref="Whole"/>) is followed only until
        /// it is known for no speck: past that many vertices, or at one already known for none.
        /// </summary>
        private static unsafe void Specks(in Region g, byte* piece)
        {
            var found = stackalloc int[Speck + 1];
            for (var s = 0; s < g.Count; s++)
            {
                if (piece[s] != Unseen) continue;
                var n = 1;
                found[0] = s;
                piece[s] = Seen;
                var whole = false;
                for (var h = 0; h < n && !whole; h++)
                {
                    var near = g.Near + found[h] * 6;
                    var joined = Joined(g.Corners[found[h]]);
                    for (var j = 0; j < 6 && !whole; j++)
                    {
                        var o = near[j];
                        if ((joined & (1 << j)) == 0 || o >= g.Count || piece[o] == Seen) continue;
                        whole = piece[o] == Whole || n > Speck;
                        if (whole) continue;
                        found[n++] = o;
                        piece[o] = Seen;
                    }
                }

                var all = whole || n > Speck ? Whole : Lone;
                for (var h = 0; h < n; h++) piece[found[h]] = all;
            }
        }

        /// <summary>What <see cref="Specks"/> knows of a vertex: nothing yet; it is being followed; it is of a piece that is drawn; of a speck.</summary>
        private const byte Unseen = 0, Seen = 1, Whole = 2, Lone = 3;

        /// <summary>
        /// Whether the mesh joins the vertex of a cell (<paramref name="corners"/>: which of its eight corners are solid) to
        /// the one beside it across each of its sides (bits 0–5: −x, +x, −y, +y, −z, +z): a quad does where an edge of the
        /// face between them crosses the iso level — its four corners not all on one side of it. Where they are, the two lie on two sheets of the surface (a
        /// speck of ground and the crater wall a cell off, the two sides of a crack or of a thin wall): the pieces of the
        /// surface are made of joined vertices (<see cref="Specks"/>).
        /// </summary>
        private static int Joined(int corners) =>
            Mixed(corners, 0x55) | (Mixed(corners, 0xAA) << 1) | (Mixed(corners, 0x33) << 2) | (Mixed(corners, 0xCC) << 3) | (Mixed(corners, 0x0F) << 4) | (Mixed(corners, 0xF0) << 5);

        /// <summary>1 if the corners of a cell's face (<paramref name="face"/>) are not all alike.</summary>
        private static int Mixed(int corners, int face) => (corners & face) != 0 && (corners & face) != face ? 1 : 0;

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

        // ---------------------------------------------------------------- a region's cells

        /// <summary>A cell the surface crosses and draws a vertex in.</summary>
        internal struct Drawn
        {
            /// <summary>Its vertex, as <see cref="Vertices"/> gives it: xyz from the cell's minimum corner, w = 1 + the sides of thin ground it is held on.</summary>
            public float4 Vertex;
            /// <summary>Which it is, from the cell c0 − 1.</summary>
            public int3 Cell;
            /// <summary>Which of its corners are ground (x in bit 0 of a corner's number, y in bit 1, z in bit 2).</summary>
            public int Corners;
        }

        /// <summary>A row of cells along x with a vertex in it: its first vertex, where it lies, and how many cells off the chunk's own.</summary>
        private unsafe struct Row
        {
            public int First, Y, Z, Off;
            /// <summary>Which of its cells the surface crosses, a bit each.</summary>
            public ulong* Crossed;
        }

        /// <summary>The vertices of a region: numbered as their cells come, along x first, then z, then y.</summary>
        private unsafe struct Region
        {
            /// <summary>Vertices; cells along a side; words of bits a row of them; and words and cells from a row to the one a cell farther along y.</summary>
            public int Count, Side, Words, WordsUp, CellsUp;
            /// <summary>Per vertex: its cell's x in the region, which of its corners are ground, its normal (w = 0), and the vertices beside it (−x, +x, −y, +y, −z, +z; none: <see cref="Count"/> + which side).</summary>
            public int* Across;
            public byte* Corners;
            public float4* Normals;
            public int* Near;
            /// <summary>Per cell the surface crosses: its vertex.</summary>
            public int* Slot;

            public static bool Has(ulong* row, int x) => ((row[x >> 6] >> (x & 63)) & 1) != 0;

            /// <summary>How many of a row's vertices lie before its cell <paramref name="x"/>.</summary>
            public static int Before(ulong* row, int x)
            {
                var n = 0;
                for (; x > 63; x -= 64) n += math.countbits(*row++);
                return n + math.countbits(*row & ((1UL << x) - 1));
            }

            /// <summary>The vertex two cells off across side <paramref name="j"/>, or -1.</summary>
            public int TwoOff(in Row row, int x, int j)
            {
                var step = (j & 1) == 0 ? -2 : 2;
                var slots = Slot + row.Y * CellsUp + row.Z * Side;
                if (j > 3) return Has(row.Crossed + step * Words, x) ? slots[step * Side + x] : -1;
                if (j > 1) return Has(row.Crossed + step * WordsUp, x) ? slots[step * CellsUp + x] : -1;
                return (uint)(x + step) < (uint)Side && Has(row.Crossed, x + step) ? slots[x + step] : -1;
            }
        }

        /// <summary>Which of <paramref name="n"/> samples are ground, into the bits of a row from <paramref name="at"/> on.</summary>
        private static unsafe void Ground(byte* samples, int n, ulong* row, int at)
        {
            var i = 0;
            for (; i + 8 <= n; i += 8) Put(row, at + i, Eight(samples + i));
            if (i == n) return;
            if (n >= 8) Put(row, at + n - 8, Eight(samples + n - 8)); // (some of them once more)
            else for (; i < n; i++) row[(at + i) >> 6] |= (ulong)(samples[i] >> 7) << ((at + i) & 63);
        }

        /// <summary>Which of eight samples are ground (<see cref="VoxelGrid.Iso"/> is 128: the top bit says which), a bit each.</summary>
        internal static unsafe ulong Eight(byte* samples) => ((*(ulong*)samples >> 7) & 0x0101010101010101UL) * 0x0102040810204080UL >> 56;

        private static unsafe void Put(ulong* row, int at, ulong eight)
        {
            row[at >> 6] |= eight << (at & 63);
            if ((at & 63) > 56) row[(at >> 6) + 1] |= eight >> (64 - (at & 63));
        }

        /// <summary>The bits <paramref name="first"/> … <paramref name="last"/> of a row, in its word <paramref name="w"/>.</summary>
        private static ulong Between(int first, int last, int w)
        {
            int lo = math.clamp(first - 64 * w, 0, 64), hi = math.clamp(last + 1 - 64 * w, 0, 64);
            return (hi == 64 ? ulong.MaxValue : (1UL << hi) - 1) & ~(lo == 64 ? ulong.MaxValue : (1UL << lo) - 1);
        }

        /// <summary>
        /// Relaxed vertex offsets for the cells (c0 - 1 .. c0 + size - 1)³, indexed ((y * span + z) * span + x) with
        /// span = size + 1: xyz = position relative to the cell's minimum corner, w ≥ 1 where the cell has a vertex (1 + the
        /// sides of thin ground it is held on: pass it to <see cref="Hold"/>); w = 0 where it has none — no surface crosses
        /// it, or the piece of surface its vertex is on is a speck, not drawn (<see cref="Speck"/>).
        /// </summary>
        public static unsafe void Vertices(NativeArray<byte> density, int sizeX, int sizeY, int sizeZ, int3 c0, int size,
            NativeArray<float4> output)
        {
            var span = size + 1;
            var into = (float4*)output.GetUnsafePtr();
            UnsafeUtility.MemClear(into, output.Length * (long)sizeof(float4));
            var sheet = Sheet(density, sizeX, sizeY, sizeZ, c0, size);
            for (var i = 0; i < sheet.Length; i++) into[(sheet[i].Cell.y * span + sheet[i].Cell.z) * span + sheet[i].Cell.x] = sheet[i].Vertex;
            sheet.Dispose();
        }

        /// <summary>
        /// The cells among (c0 - 1 .. c0 + size - 1)³ that have a vertex, along x first, then z, then y: what
        /// <see cref="Vertices"/> says, without the cells that have none. (Allocator.Temp: to be disposed of.)
        /// </summary>
        internal static unsafe NativeList<Drawn> Sheet(NativeArray<byte> density, int sizeX, int sizeY, int sizeZ, int3 c0, int size)
        {
            const int k = Iterations;
            int ps = size + 1 + 2 * k, side = ps + 1, words = (ps >> 6) + 1; // (a row has one sample more than cells)
            var p0 = c0 - (1 + k);
            var samples = (byte*)density.GetUnsafeReadOnlyPtr();
            var layer = sizeZ * sizeX;

            // Which samples are ground, a bit each.
            var solids = new NativeArray<ulong>(side * side * words, Allocator.Temp);
            var solid = (ulong*)solids.GetUnsafePtr();
            int x0 = math.max(p0.x, 0), x1 = math.min(p0.x + ps, sizeX - 1);
            for (var y = math.max(-p0.y, 0); y < side && p0.y + y < sizeY; y++)
            for (var z = math.max(-p0.z, 0); z < side && p0.z + z < sizeZ; z++)
                Ground(samples + ((p0.y + y) * sizeZ + p0.z + z) * sizeX + x0, x1 - x0 + 1, solid + (y * side + z) * words, x0 - p0.x);

            // Which cells the surface crosses: their corners are not all alike. Most rows are all ground or all air (under the
            // ground and over it). Two rows with nothing in them lie round the region: nobody need ask whether it ends.
            const int rim = 2;
            var wide = ps + 2 * rim;
            var crossings = new NativeArray<ulong>(wide * wide * words, Allocator.Temp);
            var crossed = (ulong*)crossings.GetUnsafePtr();
            var rowsOf = new NativeArray<Row>(ps * ps + 1, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
            var rows = (Row*)rowsOf.GetUnsafePtr();
            int first = math.max(-p0.x, 0), last = math.min(ps - 1, sizeX - 2 - p0.x); // (the cells of a row that are in the field)
            int rowCount = 0, n = 0;
            for (var y = math.max(-p0.y, 0); y < ps && p0.y + y <= sizeY - 2; y++)
            for (var z = math.max(-p0.z, 0); z < ps && p0.z + z <= sizeZ - 2; z++)
            {
                ulong* a = solid + (y * side + z) * words, b = a + side * words, c = a + words, d = b + words;
                var row = crossed + ((y + rim) * wide + z + rim) * words;
                var before = n;
                for (var w = 0; w < words; w++)
                {
                    ulong any = a[w] | b[w] | c[w] | d[w], all = a[w] & b[w] & c[w] & d[w];
                    ulong anyNext = any >> 1, allNext = all >> 1;
                    if (w + 1 < words)
                    {
                        anyNext |= (a[w + 1] | b[w + 1] | c[w + 1] | d[w + 1]) << 63;
                        allNext |= (a[w + 1] & b[w + 1] & c[w + 1] & d[w + 1]) << 63;
                    }

                    row[w] = (any | anyNext) & ~(all & allNext) & Between(first, last, w);
                    n += math.countbits(row[w]);
                }

                if (n == before) continue;
                var off = math.max(math.max(k - y, y - (ps - 1 - k)), math.max(k - z, z - (ps - 1 - k)));
                rows[rowCount++] = new Row { First = before, Y = y, Z = z, Off = math.max(off, 0), Crossed = row };
            }

            rows[rowCount].First = n;
            solids.Dispose();
            var sheet = new NativeList<Drawn>(math.max(n, 1), Allocator.Temp);
            if (n > 0)
            {
                // The vertices as Surface Nets puts them.
                var g = new Region { Count = n, Side = ps, Words = words, WordsUp = wide * words, CellsUp = ps * ps };
                var slot = new NativeArray<int>(ps * ps * ps, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
                var across = new NativeArray<int>(n, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
                var near = new NativeArray<int>(n * 6, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
                var corners = new NativeArray<byte>(n, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
                var pieces = new NativeArray<byte>(n, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
                var pinned = new NativeArray<byte>(n, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
                var vectors = new NativeArray<float4>(n * 5 + 12, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
                var codes = new NativeArray<int>(n, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
                var shares = new NativeArray<float>(n, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
                g.Slot = (int*)slot.GetUnsafePtr();
                g.Across = (int*)across.GetUnsafePtr();
                g.Near = (int*)near.GetUnsafePtr();
                g.Corners = (byte*)corners.GetUnsafePtr();
                byte* piece = (byte*)pieces.GetUnsafePtr(), pin = (byte*)pinned.GetUnsafePtr();
                g.Normals = (float4*)vectors.GetUnsafePtr();
                float4* lows = g.Normals + n, highs = lows + n, from = highs + n, to = from + n + 6;
                var code = (int*)codes.GetUnsafePtr();
                var share = (float*)shares.GetUnsafePtr();
                for (var r = 0; r < rowCount; r++)
                {
                    ref var row = ref rows[r];
                    int cy = p0.y + row.Y, cz = p0.z + row.Z;
                    var s00 = samples + (cy * sizeZ + cz) * sizeX + p0.x;
                    byte* s10 = s00 + layer, s01 = s00 + sizeX, s11 = s10 + sizeX;
                    var slots = g.Slot + row.Y * g.CellsUp + row.Z * ps;
                    var v = row.First;
                    for (var w = 0; w < words; w++)
                    for (var bits = row.Crossed[w]; bits != 0; bits &= bits - 1, v++)
                    {
                        var x = (w << 6) + math.tzcnt(bits);
                        slots[x] = v;
                        g.Across[v] = x;
                        g.Corners[v] = (byte)Raw(s00 + x, s10 + x, s01 + x, s11 + x, out from[v], out g.Normals[v]);
                        var sides = BorderSides(p0.x + x, cz, sizeX, sizeZ);
                        pin[v] = (byte)sides;
                        if (sides != 0) from[v] = new float4(BorderVertex(density, sizeX, sizeY, sizeZ, new int3(p0.x + x, cy, cz), sides, from[v].xyz), 0f);
                    }
                }

                // Those beside them. One that is not there has a stand-in: a place that, a cell farther on, is nothing.
                for (var j = 0; j < 6; j++) from[n + j] = to[n + j] = -Offset(j);
                for (var r = 0; r < rowCount; r++)
                {
                    ref var row = ref rows[r];
                    ulong* under = row.Crossed - g.WordsUp, over = row.Crossed + g.WordsUp, front = row.Crossed - words, behind = row.Crossed + words;
                    var slots = g.Slot + row.Y * g.CellsUp + row.Z * ps;
                    for (var v = row.First; v < rows[r + 1].First; v++)
                    {
                        var x = g.Across[v];
                        var beside = g.Near + v * 6;
                        beside[0] = x > 0 && Region.Has(row.Crossed, x - 1) ? v - 1 : n;
                        beside[1] = x < ps - 1 && Region.Has(row.Crossed, x + 1) ? v + 1 : n + 1;
                        beside[2] = Region.Has(under, x) ? slots[x - g.CellsUp] : n + 2;
                        beside[3] = Region.Has(over, x) ? slots[x + g.CellsUp] : n + 3;
                        beside[4] = Region.Has(front, x) ? slots[x - ps] : n + 4;
                        beside[5] = Region.Has(behind, x) ? slots[x + ps] : n + 5;
                        piece[v] = row.Off >= k || x == 0 || x == ps - 1 ? Whole : Unseen;
                    }
                }

                Specks(g, piece);

                // Where each may go. (Those of the region's outermost cells never move: they are only read.)
                for (var r = 0; r < rowCount; r++)
                {
                    ref var row = ref rows[r];
                    if (row.Off >= k) continue;
                    for (var v = row.First; v < rows[r + 1].First; v++)
                    {
                        if (g.Across[v] == 0 || g.Across[v] == ps - 1) continue;
                        code[v] = Holds(g, row, v, out lows[v], out highs[v], out var count);
                        share[v] = math.max(count, 1);
                        if (count == 0 || pin[v] != 0) lows[v] = highs[v] = from[v]; // (the field's rim never moves: the ground outside is built to it)
                    }
                }

                // The passes. What the chunk's own vertices still take from after pass it (a pass reaches a cell) are those within
                // k − 1 − it cells of them: no others are moved.
                float4 o0 = Offset(0), o1 = Offset(1), o2 = Offset(2), o3 = Offset(3), o4 = Offset(4), o5 = Offset(5);
                for (var it = 0; it < k; it++)
                {
                    for (var r = 0; r < rowCount; r++)
                    {
                        ref var row = ref rows[r];
                        if (row.Off > k - 1 - it) continue;
                        int v = row.First + Region.Before(row.Crossed, it + 1), end = row.First + Region.Before(row.Crossed, ps - 1 - it);
                        for (; v < end; v++)
                        {
                            var beside = g.Near + v * 6;
                            var sum = o0 + from[beside[0]];
                            sum += o1 + from[beside[1]];
                            sum += o2 + from[beside[2]];
                            sum += o3 + from[beside[3]];
                            sum += o4 + from[beside[4]];
                            sum += o5 + from[beside[5]];
                            var p = from[v];
                            var normal = g.Normals[v];
                            var move = Rate * (sum / share[v] - p);
                            var outward = math.max(math.csum(move * normal), 0f);
                            move -= normal * (outward * (1f - ConcaveShare));
                            to[v] = math.clamp(p + move, lows[v], highs[v]);
                        }
                    }

                    var turned = from;
                    from = to;
                    to = turned;
                }

                for (var r = 0; r < rowCount; r++)
                {
                    ref var row = ref rows[r];
                    if (row.Off > 0) continue;
                    for (int v = row.First + Region.Before(row.Crossed, k), end = row.First + Region.Before(row.Crossed, ps - k); v < end; v++)
                        if (piece[v] != Lone)
                            sheet.AddNoResize(new Drawn { Vertex = new float4(from[v].xyz, 1f + code[v]), Cell = new int3(g.Across[v], row.Y, row.Z) - k, Corners = g.Corners[v] });
                }

                slot.Dispose();
                across.Dispose();
                near.Dispose();
                corners.Dispose();
                pieces.Dispose();
                pinned.Dispose();
                vectors.Dispose();
                codes.Dispose();
                shares.Dispose();
            }

            crossings.Dispose();
            rowsOf.Dispose();
            return sheet;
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

        private static float4 Offset(int j) =>
            j == 0 ? new float4(-1, 0, 0, 0) : j == 1 ? new float4(1, 0, 0, 0) : j == 2 ? new float4(0, -1, 0, 0)
            : j == 3 ? new float4(0, 1, 0, 0) : j == 4 ? new float4(0, 0, -1, 0) : new float4(0, 0, 1, 0);

        /// <summary>
        /// Plain Surface Nets vertex of a cell the surface crosses (average of its edge crossings; its samples: x and x + 1 of
        /// the rows at y and z, y + 1 and z, y and z + 1, y + 1 and z + 1), the outward normal (out of the ground) from its corner
        /// densities, both with w = 0; and which of its corners are ground.
        /// </summary>
        private static unsafe int Raw(byte* s00, byte* s10, byte* s01, byte* s11, out float4 vertex, out float4 normal)
        {
            // The corners: x in bit 0 of their number, y in bit 1, z in bit 2.
            float4 low = new float4(s00[0], s00[1], s10[0], s10[1]), high = new float4(s01[0], s01[1], s11[0], s11[1]);
            var corners = (s00[0] >> 7) | (s00[1] >> 7 << 1) | (s10[0] >> 7 << 2) | (s10[1] >> 7 << 3)
                | (s01[0] >> 7 << 4) | (s01[1] >> 7 << 5) | (s11[0] >> 7 << 6) | (s11[1] >> 7 << 7);

            var gx = low.y + low.w + high.y + high.w - (low.x + low.z + high.x + high.z);
            var gy = low.z + low.w + high.z + high.w - (low.x + low.y + high.x + high.y);
            var gz = math.csum(high) - math.csum(low);
            var squared = gx * gx + gy * gy + gz * gz; // (whole numbers: nothing is rounded)
            normal = squared > 1e-6f ? -(math.rsqrt(squared) * new float4(gx, gy, gz, 0f)) : new float4(0f, 1f, 0f, 0f);

            // Where the surface crosses the cell's edges along x (corners 0–1, 2–3, 4–5, 6–7), y (0–2, 1–3, 4–6, 5–7) and z
            // (0–4, 1–5, 2–6, 3–7), how far along each: 0 where it does not.
            float4 xa = new float4(low.xz, high.xz), xb = new float4(low.yw, high.yw);
            float4 ya = new float4(low.xy, high.xy), yb = new float4(low.zw, high.zw);
            bool4 xOn = xa >= VoxelGrid.Iso != xb >= VoxelGrid.Iso, yOn = ya >= VoxelGrid.Iso != yb >= VoxelGrid.Iso, zOn = low >= VoxelGrid.Iso != high >= VoxelGrid.Iso;
            var tx = math.select(0f, (Threshold - xa) / (xb - xa), xOn);
            var ty = math.select(0f, (Threshold - ya) / (yb - ya), yOn);
            var tz = math.select(0f, (Threshold - low) / (high - low), zOn);
            float4 x1 = math.select(0f, 1f, xOn), y1 = math.select(0f, 1f, yOn), z1 = math.select(0f, 1f, zOn);
            // Their places summed edge by edge: along its own axis how far, along the others 0 or 1.
            var px = tx.x + tx.y + tx.z + tx.w + y1.y + y1.w + z1.y + z1.w;
            var py = x1.y + x1.w + ty.x + ty.y + ty.z + ty.w + z1.z + z1.w;
            var pz = x1.z + x1.w + y1.z + y1.w + tz.x + tz.y + tz.z + tz.w;
            var crossings = math.countbits(((corners ^ (corners >> 1)) & 0x55) | (((corners ^ (corners >> 2)) & 0x33) << 8) | (((corners ^ (corners >> 4)) & 0x0F) << 16));
            vertex = new float4(px, py, pz, 0f) / crossings;
            return corners;
        }
    }
}
