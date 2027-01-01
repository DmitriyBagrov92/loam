using System.Runtime.InteropServices;
using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;

namespace Loam
{
    /// <summary>Terrain vertex: position, normal, colour (debris/debug), ground-layer weights 0-3 (UV0) and 4-7 (UV1).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct TerrainVertex
    {
        public float3 Position;
        public float3 Normal;
        public Color32 Color;
        public float4 WeightsA;
        public float4 WeightsB;
    }

    /// <summary>
    /// Burst port of <see cref="SurfaceNetsMesher.Build"/>: one chunk per job index, written straight into a
    /// <see cref="Mesh.MeshData"/> (ApplyAndDisposeWritableMeshData on the main thread). Same vertices, normals,
    /// colours and layer weights as the managed mesher, so the terrain shader and colliders are unchanged.
    /// It works on the cells that have a vertex alone (<see cref="SurfaceRelax.Sheet"/>).
    /// </summary>
    [BurstCompile]
    public struct SurfaceNetsJob : IJobParallelFor
    {
        [ReadOnly] public NativeArray<byte> Density;
        [ReadOnly] public NativeArray<byte> Material;
        /// <summary>Optional (Detail &gt; 0): loose flags, for stronger relief on disturbed ground.</summary>
        [ReadOnly] public NativeArray<byte> Loose;
        /// <summary>Scale of <see cref="TerrainDetail"/> relief (0 = exact Surface Nets, 1 = game look).</summary>
        public float Detail;
        [ReadOnly] public NativeArray<Color32> MaterialColors;
        [ReadOnly] public NativeArray<int3> ChunkOrigins;
        public int SizeX, SizeY, SizeZ, ChunkSize;
        public float VoxelSize;
        public Mesh.MeshDataArray Output;
        [NativeDisableParallelForRestriction] public NativeArray<int> IndexCounts;
        /// <summary>Per chunk: local-space bounds (min, max). MeshData doesn't compute mesh bounds — the caller assigns them.</summary>
        [NativeDisableParallelForRestriction] public NativeArray<float3x2> Bounds;

        // ---- easing: the drawn surface moves to its new shape over a moment instead of jumping there.
        // The mesh's smoothing (SurfaceRelax) re-places vertices by up to 15 cm when the ground under them changes by a
        // few density units; drawn at once, the ground twitched as clods went into it. Every vertex therefore also
        // carries where its cell's vertex was drawn until now and when it left there (vertex stream 1: xyz, time); the
        // terrain shader draws it on the way (see TerrainEase). The collider and everything that reads stream 0 get the
        // new shape at once.
        /// <summary>
        /// Per chunk × <see cref="TerrainEaseHistory.Around"/>: the history slot of the chunk at each offset around it
        /// (<see cref="TerrainEaseHistory.AroundIndex"/>; <see cref="TerrainEaseHistory.Self"/> = its own) to read what
        /// is drawn of its cells — or -1: nothing is known of that chunk (it has no slot, or has just been given one and
        /// has written nothing yet). A vertex of a cell of an unknown chunk is drawn where it is: it may be an old vertex
        /// that has not moved, and must not be taken for a new one.
        /// </summary>
        [ReadOnly] public NativeArray<int> HistoryAround;
        /// <summary>Per chunk: the slot it writes what it draws into, or -1 (it is not remembered).</summary>
        [ReadOnly] public NativeArray<int> HistorySlots;
        /// <summary>Per slot: which of its two buffers says what is drawn now (the other is written in this batch).</summary>
        [ReadOnly] public NativeArray<byte> HistoryWhich;
        /// <summary>
        /// Per slot × buffer × cell of the slot's chunk (<see cref="TerrainEase.Cells"/>): where the cell's vertex is drawn
        /// from (xyz, grid space) and since when (w) / where it is going (x = NaN: no vertex). See <see cref="TerrainEaseHistory"/>.
        /// </summary>
        [NativeDisableParallelForRestriction] public NativeArray<float4> HistoryFrom;
        [NativeDisableParallelForRestriction] public NativeArray<float3> HistoryTo;
        /// <summary>… and the look the vertex is drawn from and the look it is going to.</summary>
        [NativeDisableParallelForRestriction] public NativeArray<TerrainLook> HistoryFromLook, HistoryToLook;
        /// <summary>The ease clock now (<see cref="TerrainEase.Clock"/>).</summary>
        public float Now;
        /// <summary>
        /// The grid's <see cref="VoxelGrid.NativeVertex"/>: each chunk writes, for its own cells, where it draws their
        /// vertices and across which edges it draws faces (the grains lie on the ground as it is drawn). Must be the
        /// grid's (or any array of its length).
        /// </summary>
        [NativeDisableParallelForRestriction] public NativeArray<int> Vertex;

        /// <summary>A target closer than this (m, squared) to the one remembered is the same target: the ease carries on as it is.</summary>
        private const float SameSq = 5e-4f * 5e-4f;
        /// <summary>A vertex drawn further than this (m, squared) from its target sets out for it; nearer, it is there.</summary>
        private const float MovedSq = 2e-4f * 2e-4f;

        private static int FloorDiv(int a, int b) => a >= 0 ? a / b : -((-a + b - 1) / b);

        /// <summary>Nothing is known of the chunk a cell lies in (<see cref="Remembered"/>).</summary>
        private const int Unknown = -2;

        /// <summary>
        /// Where the history says what is drawn now for a cell of the world; -1: its chunk is known and the cell has no
        /// vertex; <see cref="Unknown"/>: nothing is known of its chunk. The answer is the same whichever chunk of the
        /// batch asks: a cell has one entry, in the slot of the chunk it lies in.
        /// </summary>
        private int Remembered(int index, int3 chunk, int3 cell)
        {
            if (HistoryAround.Length < (index + 1) * TerrainEaseHistory.Around) return Unknown;
            var size = ChunkSize;
            var owner = new int3(FloorDiv(cell.x, size), FloorDiv(cell.y, size), FloorDiv(cell.z, size));
            var d = owner - chunk;
            if (math.any(d < -1) || math.any(d > 1)) return Unknown;
            var slot = HistoryAround[index * TerrainEaseHistory.Around + TerrainEaseHistory.AroundIndex(d.x, d.y, d.z)];
            if (slot < 0) return Unknown;
            var l = cell - owner * size;
            var at = (slot * 2 + HistoryWhich[slot]) * (size * size * size) + (l.y * size + l.z) * size + l.x;
            return math.isnan(HistoryTo[at].x) ? -1 : at;
        }

        private static float LookApart(in TerrainLook a, in TerrainLook b) =>
            math.lengthsq(a.Look - b.Look) + math.lengthsq(a.WeightsA - b.WeightsA) + math.lengthsq(a.WeightsB - b.WeightsB);

        private int Idx(int x, int y, int z) => (y * SizeZ + z) * SizeX + x;

        private byte Sample(int x, int y, int z)
        {
            if (y < 0) return 255;
            if (y >= SizeY) return 0;
            x = math.clamp(x, 0, SizeX - 1);
            z = math.clamp(z, 0, SizeZ - 1);
            return Density[Idx(x, y, z)];
        }

        /// <summary>Vertex colour: a = how much of the ground here is loose, r = how much is bound by the support spray.</summary>
        private static Color32 WithLoose(Color32 c, float loose, float stable)
        {
            c.a = TerrainDetail.LooseByte(loose);
            c.r = TerrainDetail.LooseByte(stable);
            return c;
        }

        /// <summary>
        /// Writes the bounds of the blocks of a chunk's cells after the cells (<see cref="VoxelGrid.NativeVertex"/>): from
        /// <paramref name="far"/> (per block, the farthest offset along each axis) and <paramref name="layers"/> (per block,
        /// its layers with a face drawn from a cell) — or, not created (a chunk not aligned to the blocks),
        /// <see cref="VoxelGrid.AnyVertexBound"/> for every block it touches.
        /// </summary>
        private void WriteBounds(int cx0, int cy0, int cz0, int size, NativeArray<int3> far, NativeArray<int> layers)
        {
            const int block = VoxelGrid.VertexBlock;
            int bx = VoxelGrid.VertexBlocks(SizeX), by = VoxelGrid.VertexBlocks(SizeY), bz = VoxelGrid.VertexBlocks(SizeZ);
            var at = SizeX * SizeY * SizeZ;
            var lo = math.max(new int3(cx0, cy0, cz0), 0) / block;
            var hi = math.min(new int3(cx0, cy0, cz0) + size - 1, new int3(SizeX, SizeY, SizeZ) - 1) / block;
            var blocks = size / block;
            for (var y = lo.y; y <= hi.y; y++)
            for (var z = lo.z; z <= hi.z; z++)
            for (var x = lo.x; x <= hi.x; x++)
            {
                var bound = VoxelGrid.AnyVertexBound;
                if (far.IsCreated)
                {
                    var b = ((y - cy0 / block) * blocks + z - cz0 / block) * blocks + x - cx0 / block;
                    var m = far[b];
                    bound = m.x | (m.y << 8) | (m.z << 16) | (layers[b] << 24);
                }

                Vertex[at + (y * bz + z) * bx + x] = bound;
            }
        }

        public unsafe void Execute(int index)
        {
            var o = ChunkOrigins[index];
            int cx0 = o.x, cy0 = o.y, cz0 = o.z, size = ChunkSize;
            var span = size + 1;
            int stepZ = SizeX, stepY = SizeZ * SizeX; // (from a sample to the one beside it)
            var density = (byte*)Density.GetUnsafeReadOnlyPtr();
            var material = (byte*)Material.GetUnsafeReadOnlyPtr();
            var flags = (byte*)Loose.GetUnsafeReadOnlyPtr();
            var drawnAt = (int*)Vertex.GetUnsafePtr();

            // What this chunk remembers is written into its slot's other buffer (cleared first: a cell with no vertex
            // now has none remembered); what is drawn now — of its own cells and of its neighbours' — is read from the
            // buffers nobody writes in this batch.
            var chunk = new int3(cx0, cy0, cz0) / size;
            var own = size * size * size;
            var slot = HistorySlots.Length > index ? HistorySlots[index] : -1;
            var write = slot >= 0 ? (slot * 2 + 1 - HistoryWhich[slot]) * own : -1;
            if (write >= 0)
            {
                var nothing = new float3(float.NaN, 0, 0);
                var going = (float3*)HistoryTo.GetUnsafePtr() + write;
                for (var c = 0; c < own; c++) going[c] = nothing;
            }

            // What this chunk says of where its ground is drawn is said anew: a cell the surface has left has nothing.
            for (var y = cy0; y < cy0 + size && y < SizeY; y++)
            for (var z = cz0; z < cz0 + size && z < SizeZ; z++)
                UnsafeUtility.MemClear(drawnAt + Idx(cx0, y, z), math.min(size, SizeX - cx0) * (long)sizeof(int)); // (VoxelGrid.NoVertex)

            // How far the vertices of each block of this chunk's cells lie off their cells' middles (VoxelGrid.NativeVertex,
            // after the cells): kept as they are written. A chunk not aligned to the blocks says "anywhere" of each it
            // touches — a block it shares with another chunk is not its alone to say.
            const int block = VoxelGrid.VertexBlock;
            var bounded = Vertex.Length >= SizeX * SizeY * SizeZ + VoxelGrid.VertexBlocks(SizeX) * VoxelGrid.VertexBlocks(SizeY) * VoxelGrid.VertexBlocks(SizeZ);
            var aligned = size % block == 0 && cx0 >= 0 && cy0 >= 0 && cz0 >= 0 && cx0 % block == 0 && cy0 % block == 0 && cz0 % block == 0;
            var blocks = size / block;
            var far = bounded && aligned ? new NativeArray<int3>(blocks * blocks * blocks, Allocator.Temp) : default;
            var layers = far.IsCreated ? new NativeArray<int>(blocks * blocks * blocks, Allocator.Temp) : default;

            // The cells with a vertex: Surface Nets' crossing average, relaxed with its neighbours (see SurfaceRelax).
            var sheet = SurfaceRelax.Sheet(Density, SizeX, SizeY, SizeZ, o, size);
            var cells = (SurfaceRelax.Drawn*)sheet.GetUnsafeReadOnlyPtr();
            // Per cell of the chunk and of the layer before it: its vertex (-1: none), and that vertex as NativeVertex keeps it
            // (grid space): how its quads are cut (VoxelGrid.QuadCut).
            var caches = new NativeArray<int>(span * span * span, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
            var kepts = new NativeArray<float3>(span * span * span, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
            var cache = (int*)caches.GetUnsafePtr();
            var kept = (float3*)kepts.GetUnsafePtr();
            UnsafeUtility.MemSet(cache, 0xFF, caches.Length * (long)sizeof(int));
            // (A rim vertex is followed by its flange vertex; a cell has the quads of three edges, and along the rim two strips.)
            var vertices = new NativeArray<TerrainVertex>(sheet.Length * 2, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
            var easing = new NativeArray<TerrainEaseVertex>(sheet.Length * 2, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
            var indices = new NativeArray<int>(sheet.Length * 30, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
            var verts = (TerrainVertex*)vertices.GetUnsafePtr();
            var eases = (TerrainEaseVertex*)easing.GetUnsafePtr();
            var tris = (int*)indices.GetUnsafePtr();
            int vertexCount = 0, indexCount = 0;
            float3 bmin = float.MaxValue, bmax = float.MinValue;
            var origin = new float3(cx0, cy0, cz0);
            var layerWeights = stackalloc int[8];
            for (var s = 0; s < sheet.Length; s++)
            {
                ref var one = ref cells[s];
                var here = o - 1 + one.Cell;
                int cx = here.x, cy = here.y, cz = here.z, at = Idx(cx, cy, cz);

                // The gradient over the cell's corners, and over a wider stencil (cells cx-1..cx+2): sharp, near-binary cuts get
                // smooth normals instead of the axis-snapped ones an 8-corner gradient gives — those made triplanar textures
                // smear along rims.
                byte* p00 = density + at, p10 = p00 + stepY, p01 = p00 + stepZ, p11 = p10 + stepZ; // (the rows at y and z, y + 1, z + 1, both)
                var gx = p00[1] + p10[1] + p01[1] + p11[1] - (p00[0] + p10[0] + p01[0] + p11[0]);
                var gy = p10[0] + p10[1] + p11[0] + p11[1] - (p00[0] + p00[1] + p01[0] + p01[1]);
                var gz = p01[0] + p01[1] + p11[0] + p11[1] - (p00[0] + p00[1] + p10[0] + p10[1]);
                int wx = 0, wy = 0, wz = 0;
                if (cx > 0 && cy > 0 && cz > 0 && cx < SizeX - 2 && cy < SizeY - 2 && cz < SizeZ - 2)
                {
                    byte* up = p10 + stepY, down = p00 - stepY, behind = p01 + stepZ, before = p00 - stepZ;
                    wx = p00[2] + p10[2] + p01[2] + p11[2] - (p00[-1] + p10[-1] + p01[-1] + p11[-1]);
                    wy = up[0] + up[1] + up[stepZ] + up[stepZ + 1] - (down[0] + down[1] + down[stepZ] + down[stepZ + 1]);
                    wz = behind[0] + behind[1] + behind[stepY] + behind[stepY + 1] - (before[0] + before[1] + before[stepY] + before[stepY + 1]);
                }
                else
                {
                    for (var a = 0; a <= 1; a++)
                    for (var b = 0; b <= 1; b++)
                    {
                        wx += Sample(cx + 2, cy + a, cz + b) - Sample(cx - 1, cy + a, cz + b);
                        wy += Sample(cx + a, cy + 2, cz + b) - Sample(cx + a, cy - 1, cz + b);
                        wz += Sample(cx + a, cy + b, cz + 2) - Sample(cx + a, cy + b, cz - 1);
                    }
                }

                var n = -new float3(gx * 2 + wx, gy * 2 + wy, gz * 2 + wz);
                n = math.lengthsq(n) > 1e-6f ? math.normalize(n) : new float3(0, 1, 0);

                // What its corners are of, each weighing its density (an air corner a little).
                int densest = at, most = -1, total = 0, loosely = 0, bound = 0;
                for (var k = 0; k < 8; k++) layerWeights[k] = 0;
                for (var c = 0; c < 8; c++)
                {
                    var i = at + (c & 1) + ((c >> 1) & 1) * stepY + ((c >> 2) & 1) * stepZ;
                    int d = density[i], w = d + 8, flag = flags[i];
                    if (d > most) (most, densest) = (d, i);
                    layerWeights[math.min((int)material[i], 7)] += w;
                    loosely += (flag & GroundFlags.Loose) != 0 ? w : 0;
                    bound += (flag & GroundFlags.Stable) != 0 ? w : 0;
                    total += w;
                }

                var inv = 1f / total;
                float loose = loosely * inv, stable = bound * inv;
                var cell = new float3(cx, cy, cz) + one.Vertex.xyz;
                if (Detail > 0f && !SurfaceRelax.OnBorder(cx, cz, SizeX, SizeZ)) // the rim stays on the boundary line
                {
                    TerrainDetail.ApplyInCell(ref cell, ref n, Detail * TerrainDetail.Amplitude(loose), here);
                    cell = SurfaceRelax.Hold(cell, here, one.Vertex.w); // (thin ground stays the right way out)
                }

                var packed = VoxelGrid.PackVertex(cell - new float3(cx + 0.5f, cy + 0.5f, cz + 0.5f));
                var its = math.all(one.Cell > 0); // (its own cells only: the layer before them is its neighbours')
                if (its)
                {
                    drawnAt[at] = packed;
                    if (far.IsCreated)
                    {
                        var b = (((cy - cy0) / block) * blocks + (cz - cz0) / block) * blocks + (cx - cx0) / block;
                        far[b] = math.max(far[b], math.abs(new int3((sbyte)(packed & 0xFF), (sbyte)((packed >> 8) & 0xFF), (sbyte)((packed >> 16) & 0xFF))));
                    }
                }

                var cell0 = (one.Cell.y * span + one.Cell.z) * span + one.Cell.x;
                cache[cell0] = vertexCount;
                kept[cell0] = VoxelGrid.UnpackVertex(packed, cx, cy, cz);
                var position = (cell - origin) * VoxelSize;
                var weightsA = new float4(layerWeights[0], layerWeights[1], layerWeights[2], layerWeights[3]) * inv;
                var weightsB = new float4(layerWeights[4], layerWeights[5], layerWeights[6], layerWeights[7]) * inv;
                verts[vertexCount] = new TerrainVertex
                {
                    Position = position,
                    Normal = n,
                    Color = WithLoose(MaterialColors[math.min((int)material[densest], MaterialColors.Length - 1)], loose, stable),
                    WeightsA = weightsA,
                    WeightsB = weightsB,
                };
                bmin = math.min(bmin, position);
                bmax = math.max(bmax, position);
                var look = new TerrainLook { Look = new float4(loose, stable, TerrainEase.PackNormal(n)), WeightsA = weightsA, WeightsB = weightsB };

                // Where this cell's vertex is drawn right now, and with what look — or, for a cell that had none,
                // the vertex of the nearest cell that had one, straight under or over first (the surface rose or
                // sank into this cell: the new vertex comes out of the old one, so at the rebuild the surface is
                // exactly what it was). All of it is read from the world's one history, in the grid's space: the
                // chunks that each draw a copy of this vertex get the same answer, and their copies stay together.
                var world = cell * VoxelSize;
                var from = new float4(world, TerrainEase.LongAgo);
                var fromLook = look;
                var source = Remembered(index, chunk, here);
                var itsOwn = source >= 0;
                // A cell with no vertex in a chunk that is known: a new vertex — it comes out of the nearest old
                // one. In a chunk nothing is known of, it may be an old vertex that has not moved (the chunk
                // beside this one, not rebuilt, still draws its copy there): it is drawn where it is.
                if (source == -1)
                {
                    var best = int.MaxValue;
                    for (var dy = -3; dy <= 3; dy++)
                    for (var dz = -1; dz <= 1; dz++)
                    for (var dx = -1; dx <= 1; dx++)
                    {
                        var score = math.abs(dy) + 3 * (math.abs(dx) + math.abs(dz));
                        if (score >= best) continue;
                        var old = Remembered(index, chunk, here + new int3(dx, dy, dz));
                        if (old < 0) continue;
                        best = score;
                        source = old;
                    }
                }

                if (source >= 0)
                {
                    var was = HistoryFrom[source];
                    var to = HistoryTo[source];
                    var wasLook = HistoryFromLook[source];
                    var toLook = HistoryToLook[source];
                    if (itsOwn && math.distancesq(to, world) < SameSq && LookApart(toLook, look) < 1e-5f)
                    {
                        // Going where it was going: it carries on exactly as it is (so a chunk rebuilt beside one
                        // that is not draws their shared vertices as that one still does).
                        from = was;
                        fromLook = wasLook;
                    }
                    else
                    {
                        // On its way from where and how it is drawn now (one clock for both: a restart mid-way
                        // carries each on from where it had got to).
                        var drawn = TerrainEase.Drawn(was, to, Now);
                        var drawnLook = TerrainEase.Drawn(wasLook, toLook, was.w, Now);
                        if (math.distancesq(drawn, world) > MovedSq || LookApart(drawnLook, look) > 1e-5f)
                        {
                            from = new float4(drawn, Now);
                            fromLook = drawnLook;
                        }
                    }
                }

                if (write >= 0 && its)
                {
                    var mine = write + ((cy - cy0) * size + (cz - cz0)) * size + (cx - cx0);
                    HistoryFrom[mine] = from;
                    HistoryTo[mine] = world;
                    HistoryFromLook[mine] = fromLook;
                    HistoryToLook[mine] = look;
                }

                eases[vertexCount++] = new TerrainEaseVertex { From = new float4(from.xyz - origin * VoxelSize, from.w), Look = fromLook };
                // A rim vertex is followed by its flange vertex (index + 1): see pass 3.
                var flange = SurfaceRelax.BorderFlange(cx, cz, SizeX, SizeZ);
                if (flange.y == 0f) continue;
                verts[vertexCount] = verts[vertexCount - 1];
                verts[vertexCount].Position = position = (cell + flange - origin) * VoxelSize;
                bmin = math.min(bmin, position);
                bmax = math.max(bmax, position);
                eases[vertexCount++] = new TerrainEaseVertex { From = new float4(position, TerrainEase.LongAgo), Look = look };
            }

            // The quads, each round an edge of the grid from the first corner of a cell of its own: across it the ground ends (each of the
            // three has this cell's vertex).
            for (var s = 0; s < sheet.Length; s++)
            {
                ref var one = ref cells[s];
                if (math.any(one.Cell == 0)) continue;
                var here = o - 1 + one.Cell;
                int x = here.x, y = here.y, z = here.z, corners = one.Corners;
                var s0 = (corners & 1) != 0;
                var ends = s0 ? ~corners : corners; // (the corners on the edge's other side)
                bool inX = x >= 1, inY = y >= 1, inZ = z >= 1; // (x, y, z ≤ size − 2: a cell with a vertex lies in the field)
                var drawn = 0; // (the faces drawn here, for what lies on the ground as it is drawn: VoxelGrid.NativeVertex)
                var c0 = (one.Cell.y * span + one.Cell.z) * span + one.Cell.x;
                if ((ends & 2) != 0 && inY && inZ) drawn |= Quad(tris, ref indexCount, verts, cache, kept, c0 - span * span - span, c0 - span, c0, c0 - span * span, here, s0, 0);
                if ((ends & 4) != 0 && inX && inZ) drawn |= Quad(tris, ref indexCount, verts, cache, kept, c0 - 1 - span, c0 - 1, c0, c0 - span, here, s0, 1);
                if ((ends & 16) != 0 && inX && inY) drawn |= Quad(tris, ref indexCount, verts, cache, kept, c0 - 1 - span * span, c0 - span * span, c0, c0 - 1, here, s0, 2);
                if (drawn == 0) continue;
                drawnAt[Idx(x, y, z)] |= drawn | (s0 ? VoxelGrid.CornerSolid : 0);
                if (layers.IsCreated) layers[(((y - cy0) / block) * blocks + (z - cz0) / block) * blocks + (x - cx0) / block] |= 1 << ((y - cy0) % block);
            }

            if (bounded) WriteBounds(cx0, cy0, cz0, size, far, layers);

            // Pass 3: along the field boundary the rim turns down and out, under the ground outside (SurfaceRelax.BorderFlange).
            // Same order as SurfaceNetsMesher.
            for (var cy = math.max(cy0, 0); cy < cy0 + size && cy <= SizeY - 2; cy++)
            {
                for (var side = 0; side < 2; side++)
                {
                    var cx = side == 0 ? 0 : SizeX - 2;
                    if (cx < cx0 || cx >= cx0 + size) continue;
                    for (var cz = math.max(cz0 - 1, 0); cz <= cz0 + size - 2 && cz <= SizeZ - 3; cz++)
                        Flange(tris, ref indexCount, cache, span, o, new int3(cx, cy, cz), new int3(cx, cy, cz + 1), side == 0);
                }

                for (var side = 0; side < 2; side++)
                {
                    var cz = side == 0 ? 0 : SizeZ - 2;
                    if (cz < cz0 || cz >= cz0 + size) continue;
                    for (var cx = math.max(cx0 - 1, 0); cx <= cx0 + size - 2 && cx <= SizeX - 3; cx++)
                        Flange(tris, ref indexCount, cache, span, o, new int3(cx, cy, cz), new int3(cx + 1, cy, cz), side == 1);
                }
            }

            var md = Output[index];
            var attrs = new NativeArray<VertexAttributeDescriptor>(9, Allocator.Temp);
            attrs[0] = new VertexAttributeDescriptor(VertexAttribute.Position, VertexAttributeFormat.Float32, 3);
            attrs[1] = new VertexAttributeDescriptor(VertexAttribute.Normal, VertexAttributeFormat.Float32, 3);
            attrs[2] = new VertexAttributeDescriptor(VertexAttribute.Color, VertexAttributeFormat.UNorm8, 4);
            attrs[3] = new VertexAttributeDescriptor(VertexAttribute.TexCoord0, VertexAttributeFormat.Float32, 4);
            attrs[4] = new VertexAttributeDescriptor(VertexAttribute.TexCoord1, VertexAttributeFormat.Float32, 4);
            // Stream 1 (TerrainEaseVertex): where it is drawn from and since when; the look it is drawn from.
            attrs[5] = new VertexAttributeDescriptor(VertexAttribute.TexCoord2, VertexAttributeFormat.Float32, 4, 1);
            attrs[6] = new VertexAttributeDescriptor(VertexAttribute.TexCoord3, VertexAttributeFormat.Float32, 4, 1);
            attrs[7] = new VertexAttributeDescriptor(VertexAttribute.TexCoord4, VertexAttributeFormat.Float32, 4, 1);
            attrs[8] = new VertexAttributeDescriptor(VertexAttribute.TexCoord5, VertexAttributeFormat.Float32, 4, 1);
            if (indexCount == 0) vertexCount = 0;
            md.SetVertexBufferParams(vertexCount, attrs);
            md.SetIndexBufferParams(indexCount, IndexFormat.UInt32);
            if (vertexCount > 0)
            {
                md.GetVertexData<TerrainVertex>().CopyFrom(vertices.GetSubArray(0, vertexCount));
                md.GetVertexData<TerrainEaseVertex>(1).CopyFrom(easing.GetSubArray(0, vertexCount));
                md.GetIndexData<int>().CopyFrom(indices.GetSubArray(0, indexCount));
            }
            else bmin = bmax = float3.zero;

            md.subMeshCount = 1;
            md.SetSubMesh(0, new SubMeshDescriptor(0, indexCount)
            {
                bounds = new UnityEngine.Bounds((bmin + bmax) * 0.5f, bmax - bmin),
                vertexCount = vertexCount,
            }, MeshUpdateFlags.DontValidateIndices | MeshUpdateFlags.DontNotifyMeshUsers | MeshUpdateFlags.DontRecalculateBounds);
            IndexCounts[index] = indexCount;
            Bounds[index] = new float3x2(bmin, bmax);
        }

        /// <summary>
        /// The quad of the four cells round a grid edge along <paramref name="axis"/> (from the first corner of <paramref name="cell"/>;
        /// each by its place in <paramref name="cache"/>), cut
        /// into two triangles as <see cref="VoxelGrid.QuadCut"/> says, each with its front out of the ground. What it says
        /// of the edge's cell (<see cref="VoxelGrid.NativeVertex"/>): <see cref="VoxelGrid.EdgeX"/> (Y, Z) — drawn — and
        /// <see cref="VoxelGrid.TurnX"/> (Y, Z) if it turned triangles that lie off the edge; nothing if a cell round the
        /// edge has no vertex (a speck's, <see cref="SurfaceRelax.Speck"/>).
        /// </summary>
        private static unsafe int Quad(int* tris, ref int count, TerrainVertex* verts, int* cache, float3* kept, int a, int b, int c, int d, int3 cell, bool lowerSolid, int axis)
        {
            int va = cache[a], vb = cache[b], vc = cache[c], vd = cache[d];
            if (va < 0 || vb < 0 || vc < 0 || vd < 0) return 0; // (a speck's: SurfaceRelax.Speck)
            float3 ka = kept[a], kb = kept[b], kc = kept[c], kd = kept[d];
            var cut = VoxelGrid.QuadCut(ka, kb, kc, kd, axis, cell, out var squashed);
            var turned = squashed != 0 && math.dot(VoxelGrid.SquashedNormal(ka, kb, kc, kd, cut, squashed),
                verts[va].Normal + verts[vb].Normal + verts[vc].Normal + verts[vd].Normal) < 0f;
            VoxelGrid.Windings(ka, kb, kc, kd, cut, squashed, lowerSolid, turned, out var first, out var second);
            if ((cut & VoxelGrid.QuadOtherDiagonal) != 0)
            {
                Triangle(tris, ref count, va, vb, vd, first);
                Triangle(tris, ref count, vb, vc, vd, second);
            }
            else
            {
                Triangle(tris, ref count, va, vb, vc, first);
                Triangle(tris, ref count, va, vc, vd, second);
            }

            return (VoxelGrid.EdgeX << axis) | (turned ? VoxelGrid.TurnX << axis : 0);
        }

        /// <summary>A triangle wound as given (its front to +axis), or turned round.</summary>
        private static unsafe void Triangle(int* tris, ref int count, int p, int q, int r, bool asGiven)
        {
            tris[count++] = p;
            tris[count++] = asGiven ? q : r;
            tris[count++] = asGiven ? r : q;
        }

        /// <summary>The strip between two neighbouring rim vertices and their flange vertices (each rim vertex's index + 1), facing up.</summary>
        private static unsafe void Flange(int* tris, ref int count, int* cache, int span, int3 o, int3 a, int3 b, bool flip)
        {
            var va = cache[CacheIndex(a - o, span)];
            var vb = cache[CacheIndex(b - o, span)];
            if (va < 0 || vb < 0) return;
            Triangle(tris, ref count, va, flip ? vb + 1 : vb, flip ? vb : vb + 1, true);
            Triangle(tris, ref count, va, flip ? va + 1 : vb + 1, flip ? vb + 1 : va + 1, true);
        }

        private static int CacheIndex(int3 l, int span) => ((l.y + 1) * span + (l.z + 1)) * span + (l.x + 1);
    }

    /// <summary>Cooks MeshCollider data for freshly built chunk meshes off the main thread.</summary>
    public struct BakeCollidersJob : IJobParallelFor
    {
        [ReadOnly] public NativeArray<EntityId> Meshes;

        public void Execute(int index) => Physics.BakeMesh(Meshes[index], false);
    }
}
