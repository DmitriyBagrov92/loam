using System.Runtime.InteropServices;
using Unity.Burst;
using Unity.Collections;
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

        private const byte Iso = VoxelGrid.Iso;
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

        private bool Solid(int x, int y, int z) => Sample(x, y, z) >= Iso;

        /// <summary>Vertex colour: a = how much of the ground here is loose, r = how much is bound by the support spray.</summary>
        private static Color32 WithLoose(Color32 c, float loose, float stable)
        {
            c.a = TerrainDetail.LooseByte(loose);
            c.r = TerrainDetail.LooseByte(stable);
            return c;
        }

        private static int3 Corner(int c) => new int3(c & 1, (c >> 1) & 1, (c >> 2) & 1);

        private static int2 Edge(int e)
        {
            switch (e)
            {
                case 0: return new int2(0, 1);
                case 1: return new int2(2, 3);
                case 2: return new int2(4, 5);
                case 3: return new int2(6, 7);
                case 4: return new int2(0, 2);
                case 5: return new int2(1, 3);
                case 6: return new int2(4, 6);
                case 7: return new int2(5, 7);
                case 8: return new int2(0, 4);
                case 9: return new int2(1, 5);
                case 10: return new int2(2, 6);
                default: return new int2(3, 7);
            }
        }

        public unsafe void Execute(int index)
        {
            var o = ChunkOrigins[index];
            int cx0 = o.x, cy0 = o.y, cz0 = o.z, size = ChunkSize;
            var span = size + 1;
            var cache = new NativeArray<int>(span * span * span, Allocator.Temp);
            for (var i = 0; i < cache.Length; i++) cache[i] = -1;
            var verts = new NativeList<TerrainVertex>(2048, Allocator.Temp);
            var eases = new NativeList<TerrainEaseVertex>(2048, Allocator.Temp);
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
                for (var c = 0; c < own; c++) HistoryTo[write + c] = nothing;
            }

            var tris = new NativeList<int>(4096, Allocator.Temp);
            var d = stackalloc float[8];
            var lw = stackalloc float[8];
            var origin = new float3(cx0, cy0, cz0);
            var relaxed = new NativeArray<float4>(span * span * span, Allocator.Temp);
            SurfaceRelax.Vertices(Density, SizeX, SizeY, SizeZ, o, size, relaxed);

            for (var cy = cy0 - 1; cy < cy0 + size; cy++)
            {
                if (cy < 0 || cy > SizeY - 2) continue;
                for (var cz = cz0 - 1; cz < cz0 + size; cz++)
                {
                    if (cz < 0 || cz > SizeZ - 2) continue;
                    for (var cx = cx0 - 1; cx < cx0 + size; cx++)
                    {
                        if (cx < 0 || cx > SizeX - 2) continue;
                        var mask = 0;
                        for (var c = 0; c < 8; c++)
                        {
                            var co = Corner(c);
                            d[c] = Sample(cx + co.x, cy + co.y, cz + co.z);
                            if (d[c] >= Iso) mask |= 1 << c;
                        }

                        if (mask == 0 || mask == 255) continue;

                        // Vertex: Surface Nets crossing average, relaxed with its neighbours (see SurfaceRelax).
                        var local = relaxed[((cy - cy0 + 1) * span + (cz - cz0 + 1)) * span + (cx - cx0 + 1)].xyz;
                        var gx = (d[1] + d[3] + d[5] + d[7]) - (d[0] + d[2] + d[4] + d[6]);
                        var gy = (d[2] + d[3] + d[6] + d[7]) - (d[0] + d[1] + d[4] + d[5]);
                        var gz = (d[4] + d[5] + d[6] + d[7]) - (d[0] + d[1] + d[2] + d[3]);
                        // Wide stencil (cells cx-1..cx+2): sharp, near-binary cuts get smooth normals instead of the
                        // axis-snapped ones an 8-corner gradient gives — those made triplanar textures smear along rims.
                        float wx = 0, wy = 0, wz = 0;
                        for (var a = 0; a <= 1; a++)
                        for (var b = 0; b <= 1; b++)
                        {
                            wx += Sample(cx + 2, cy + a, cz + b) - Sample(cx - 1, cy + a, cz + b);
                            wy += Sample(cx + a, cy + 2, cz + b) - Sample(cx + a, cy - 1, cz + b);
                            wz += Sample(cx + a, cy + b, cz + 2) - Sample(cx + a, cy + b, cz - 1);
                        }

                        var n = -new float3(gx * 2f + wx, gy * 2f + wy, gz * 2f + wz);
                        n = math.lengthsq(n) > 1e-6f ? math.normalize(n) : new float3(0, 1, 0);

                        var densest = 0;
                        for (var k = 0; k < 8; k++) lw[k] = 0f;
                        var total = 0f;
                        var looseW = 0f;
                        var stableW = 0f;
                        for (var c = 0; c < 8; c++)
                        {
                            if (d[c] > d[densest]) densest = c;
                            var co = Corner(c);
                            var ci = Idx(math.min(cx + co.x, SizeX - 1), math.min(cy + co.y, SizeY - 1), math.min(cz + co.z, SizeZ - 1));
                            var m = Material[ci];
                            var w = d[c] + 8f;
                            lw[math.min(m, 7)] += w;
                            if ((Loose[ci] & GroundFlags.Loose) != 0) looseW += w;
                            if ((Loose[ci] & GroundFlags.Stable) != 0) stableW += w;
                            total += w;
                        }

                        var inv = 1f / math.max(total, 1e-3f);
                        var dc = Corner(densest);
                        var di = Idx(math.min(cx + dc.x, SizeX - 1), math.min(cy + dc.y, SizeY - 1), math.min(cz + dc.z, SizeZ - 1));
                        var mi = Material[di];
                        var cell = new float3(cx, cy, cz) + local;
                        if (Detail > 0f && !SurfaceRelax.OnBorder(cx, cz, SizeX, SizeZ)) // the rim stays on the boundary line
                            TerrainDetail.Apply(ref cell, ref n, Detail * TerrainDetail.Amplitude(looseW * inv));

                        var cell0 = ((cy - cy0 + 1) * span + (cz - cz0 + 1)) * span + (cx - cx0 + 1);
                        cache[cell0] = verts.Length;
                        var vertex = new TerrainVertex
                        {
                            Position = (cell - origin) * VoxelSize,
                            Normal = n,
                            Color = WithLoose(MaterialColors[math.min(mi, MaterialColors.Length - 1)], looseW * inv, stableW * inv),
                            WeightsA = new float4(lw[0], lw[1], lw[2], lw[3]) * inv,
                            WeightsB = new float4(lw[4], lw[5], lw[6], lw[7]) * inv,
                        };
                        verts.Add(vertex);
                        var look = new TerrainLook
                        {
                            Look = new float4(looseW * inv, stableW * inv, TerrainEase.PackNormal(n)),
                            WeightsA = vertex.WeightsA,
                            WeightsB = vertex.WeightsB,
                        };
                        // Where this cell's vertex is drawn right now, and with what look — or, for a cell that had none,
                        // the vertex of the nearest cell that had one, straight under or over first (the surface rose or
                        // sank into this cell: the new vertex comes out of the old one, so at the rebuild the surface is
                        // exactly what it was). All of it is read from the world's one history, in the grid's space: the
                        // chunks that each draw a copy of this vertex get the same answer, and their copies stay together.
                        var world = cell * VoxelSize;
                        var from = new float4(world, TerrainEase.LongAgo);
                        var fromLook = look;
                        var here = new int3(cx, cy, cz);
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
                                var at = Remembered(index, chunk, here + new int3(dx, dy, dz));
                                if (at < 0) continue;
                                best = score;
                                source = at;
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

                        var ease = new TerrainEaseVertex { From = new float4(from.xyz - origin * VoxelSize, from.w), Look = fromLook };
                        if (write >= 0 && cx >= cx0 && cy >= cy0 && cz >= cz0)
                        {
                            // (Its own cell: the ring before the chunk is remembered by the neighbours it belongs to.)
                            var mine = write + ((cy - cy0) * size + (cz - cz0)) * size + (cx - cx0);
                            HistoryFrom[mine] = from;
                            HistoryTo[mine] = world;
                            HistoryFromLook[mine] = fromLook;
                            HistoryToLook[mine] = look;
                        }

                        eases.Add(ease);
                        // A rim vertex is followed by its flange vertex (index + 1): see pass 3.
                        var flange = SurfaceRelax.BorderFlange(cx, cz, SizeX, SizeZ);
                        if (flange.y != 0f)
                        {
                            vertex.Position = (cell + flange - origin) * VoxelSize;
                            verts.Add(vertex);
                            eases.Add(new TerrainEaseVertex { From = new float4(vertex.Position, TerrainEase.LongAgo), Look = look });
                        }
                    }
                }
            }

            for (var y = cy0; y < cy0 + size && y < SizeY; y++)
            for (var z = cz0; z < cz0 + size && z < SizeZ; z++)
            for (var x = cx0; x < cx0 + size && x < SizeX; x++)
            {
                var s0 = Solid(x, y, z);
                if (x + 1 < SizeX && y >= 1 && z >= 1 && y <= SizeY - 2 && z <= SizeZ - 2 && s0 != Solid(x + 1, y, z))
                    Quad(ref tris, cache, span, o, new int3(x, y - 1, z - 1), new int3(x, y, z - 1), new int3(x, y, z), new int3(x, y - 1, z), s0);
                if (y + 1 < SizeY && x >= 1 && z >= 1 && x <= SizeX - 2 && z <= SizeZ - 2 && s0 != Solid(x, y + 1, z))
                    Quad(ref tris, cache, span, o, new int3(x - 1, y, z - 1), new int3(x - 1, y, z), new int3(x, y, z), new int3(x, y, z - 1), s0);
                if (z + 1 < SizeZ && x >= 1 && y >= 1 && x <= SizeX - 2 && y <= SizeY - 2 && s0 != Solid(x, y, z + 1))
                    Quad(ref tris, cache, span, o, new int3(x - 1, y - 1, z), new int3(x, y - 1, z), new int3(x, y, z), new int3(x - 1, y, z), s0);
            }

            // Pass 3: along the field boundary the rim turns down and out, under the ground outside (SurfaceRelax.BorderFlange).
            // Same order as SurfaceNetsMesher.
            for (var cy = math.max(cy0, 0); cy < cy0 + size && cy <= SizeY - 2; cy++)
            {
                for (var side = 0; side < 2; side++)
                {
                    var cx = side == 0 ? 0 : SizeX - 2;
                    if (cx < cx0 || cx >= cx0 + size) continue;
                    for (var cz = math.max(cz0 - 1, 0); cz <= cz0 + size - 2 && cz <= SizeZ - 3; cz++)
                        Flange(ref tris, cache, span, o, new int3(cx, cy, cz), new int3(cx, cy, cz + 1), side == 0);
                }

                for (var side = 0; side < 2; side++)
                {
                    var cz = side == 0 ? 0 : SizeZ - 2;
                    if (cz < cz0 || cz >= cz0 + size) continue;
                    for (var cx = math.max(cx0 - 1, 0); cx <= cx0 + size - 2 && cx <= SizeX - 3; cx++)
                        Flange(ref tris, cache, span, o, new int3(cx, cy, cz), new int3(cx + 1, cy, cz), side == 1);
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
            var vertexCount = tris.Length == 0 ? 0 : verts.Length;
            md.SetVertexBufferParams(vertexCount, attrs);
            md.SetIndexBufferParams(tris.Length, IndexFormat.UInt32);
            if (vertexCount > 0)
            {
                md.GetVertexData<TerrainVertex>().CopyFrom(verts.AsArray());
                md.GetVertexData<TerrainEaseVertex>(1).CopyFrom(eases.AsArray());
                md.GetIndexData<int>().CopyFrom(tris.AsArray());
            }

            var bmin = new float3(float.MaxValue);
            var bmax = new float3(float.MinValue);
            for (var i = 0; i < vertexCount; i++)
            {
                bmin = math.min(bmin, verts[i].Position);
                bmax = math.max(bmax, verts[i].Position);
            }

            if (vertexCount == 0) bmin = bmax = float3.zero;
            md.subMeshCount = 1;
            md.SetSubMesh(0, new SubMeshDescriptor(0, tris.Length)
            {
                bounds = new UnityEngine.Bounds((bmin + bmax) * 0.5f, bmax - bmin),
                vertexCount = vertexCount,
            }, MeshUpdateFlags.DontValidateIndices | MeshUpdateFlags.DontNotifyMeshUsers | MeshUpdateFlags.DontRecalculateBounds);
            IndexCounts[index] = tris.Length;
            Bounds[index] = new float3x2(bmin, bmax);
        }

        private static void Quad(ref NativeList<int> tris, NativeArray<int> cache, int span, int3 o, int3 a, int3 b, int3 c, int3 d, bool lowerSolid)
        {
            var va = cache[CacheIndex(a - o, span)];
            var vb = cache[CacheIndex(b - o, span)];
            var vc = cache[CacheIndex(c - o, span)];
            var vd = cache[CacheIndex(d - o, span)];
            if (va < 0 || vb < 0 || vc < 0 || vd < 0) return;
            if (lowerSolid)
            {
                tris.Add(va); tris.Add(vb); tris.Add(vc);
                tris.Add(va); tris.Add(vc); tris.Add(vd);
            }
            else
            {
                tris.Add(va); tris.Add(vc); tris.Add(vb);
                tris.Add(va); tris.Add(vd); tris.Add(vc);
            }
        }

        /// <summary>The strip between two neighbouring rim vertices and their flange vertices (each rim vertex's index + 1), facing up.</summary>
        private static void Flange(ref NativeList<int> tris, NativeArray<int> cache, int span, int3 o, int3 a, int3 b, bool flip)
        {
            var va = cache[CacheIndex(a - o, span)];
            var vb = cache[CacheIndex(b - o, span)];
            if (va < 0 || vb < 0) return;
            if (flip)
            {
                tris.Add(va); tris.Add(vb + 1); tris.Add(vb);
                tris.Add(va); tris.Add(va + 1); tris.Add(vb + 1);
            }
            else
            {
                tris.Add(va); tris.Add(vb); tris.Add(vb + 1);
                tris.Add(va); tris.Add(vb + 1); tris.Add(va + 1);
            }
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
