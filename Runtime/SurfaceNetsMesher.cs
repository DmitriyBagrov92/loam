using UnityEngine;

namespace Loam
{
    /// <summary>
    /// Naive Surface Nets: one vertex per cell that straddles the iso surface (average of edge crossings),
    /// one quad per grid edge with a sign change. Smooth, crack-free across chunks (vertices and normals
    /// depend only on the cell's 8 corners), and needs no lookup tables.
    /// </summary>
    public static class SurfaceNetsMesher
    {
        private static readonly int[,] CornerOffsets =
        {
            { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 }, { 1, 1, 0 },
            { 0, 0, 1 }, { 1, 0, 1 }, { 0, 1, 1 }, { 1, 1, 1 },
        };

        // 12 cube edges as corner index pairs.
        private static readonly int[,] Edges =
        {
            { 0, 1 }, { 2, 3 }, { 4, 5 }, { 6, 7 }, // X
            { 0, 2 }, { 1, 3 }, { 4, 6 }, { 5, 7 }, // Y
            { 0, 4 }, { 1, 5 }, { 2, 6 }, { 3, 7 }, // Z
        };

        /// <summary>
        /// Builds the surface for the chunk whose grid points start at (<paramref name="cx0"/>, <paramref name="cy0"/>, <paramref name="cz0"/>).
        /// Vertices are chunk-local (relative to that origin) in world units.
        /// </summary>
        public static void Build(VoxelGrid g, int cx0, int cy0, int cz0, int size, Color32[] materialColors,
            MeshBuffers buffers, int[] vertexCache, float detail = 0f)
        {
            buffers.Clear();
            var span = size + 1; // cells from c0-1 .. c0+size-1
            var cacheLength = span * span * span;
            for (var i = 0; i < cacheLength; i++) vertexCache[i] = -1;
            if (KeptCache.Length < cacheLength) KeptCache = new Unity.Mathematics.float3[cacheLength];

            var vs = g.VoxelSize;
            var origin = new Vector3(cx0, cy0, cz0);
            var d = Corners;
            var relaxed = new Unity.Collections.NativeArray<Unity.Mathematics.float4>(cacheLength, Unity.Collections.Allocator.Temp);
            SurfaceRelax.Vertices(g.NativeDensity, g.SizeX, g.SizeY, g.SizeZ, new Unity.Mathematics.int3(cx0, cy0, cz0), size, relaxed);

            // Pass 1: vertices for every cell that crosses the surface.
            for (var cy = cy0 - 1; cy < cy0 + size; cy++)
            {
                if (cy < 0 || cy > g.SizeY - 2) continue;
                for (var cz = cz0 - 1; cz < cz0 + size; cz++)
                {
                    if (cz < 0 || cz > g.SizeZ - 2) continue;
                    for (var cx = cx0 - 1; cx < cx0 + size; cx++)
                    {
                        if (cx < 0 || cx > g.SizeX - 2) continue;

                        var mask = 0;
                        for (var c = 0; c < 8; c++)
                        {
                            d[c] = g.SampleDensity(cx + CornerOffsets[c, 0], cy + CornerOffsets[c, 1], cz + CornerOffsets[c, 2]);
                            if (d[c] >= VoxelGrid.Iso) mask |= 1 << c;
                        }

                        if (mask == 0 || mask == 255) continue;

                        // Vertex: Surface Nets crossing average, relaxed with its neighbours (same as SurfaceNetsJob).
                        var rl = relaxed[CacheIndex(cx - cx0 + 1, cy - cy0 + 1, cz - cz0 + 1, span)];
                        if (rl.w == 0f) continue; // (a speck, not drawn: SurfaceRelax.Speck)
                        var local = new Vector3(rl.x, rl.y, rl.z);
                        var cell = new Vector3(cx, cy, cz);

                        // Density increases into the ground; the normal points out of it.
                        var gx = (d[1] + d[3] + d[5] + d[7]) - (d[0] + d[2] + d[4] + d[6]);
                        var gy = (d[2] + d[3] + d[6] + d[7]) - (d[0] + d[1] + d[4] + d[5]);
                        var gz = (d[4] + d[5] + d[6] + d[7]) - (d[0] + d[1] + d[2] + d[3]);
                        // Same wide stencil as SurfaceNetsJob (keep the two in sync).
                        float wx = 0, wy = 0, wz = 0;
                        for (var a = 0; a <= 1; a++)
                        for (var b = 0; b <= 1; b++)
                        {
                            wx += g.SampleDensity(cx + 2, cy + a, cz + b) - g.SampleDensity(cx - 1, cy + a, cz + b);
                            wy += g.SampleDensity(cx + a, cy + 2, cz + b) - g.SampleDensity(cx + a, cy - 1, cz + b);
                            wz += g.SampleDensity(cx + a, cy + b, cz + 2) - g.SampleDensity(cx + a, cy + b, cz - 1);
                        }

                        var normal = -new Vector3(gx * 2f + wx, gy * 2f + wy, gz * 2f + wz);
                        normal = normal.sqrMagnitude > 1e-6f ? normal.normalized : Vector3.up;

                        // Layer weights: every corner votes for its material, weighted by how solid it is; the shader
                        // height-blends the two strongest. Color = densest corner's material, alpha = loose fraction.
                        var densest = 0;
                        var lw = LayerWeights;
                        System.Array.Clear(lw, 0, lw.Length);
                        var total = 0f;
                        var looseW = 0f;
                        var stableW = 0f;
                        for (var c = 0; c < 8; c++)
                        {
                            if (d[c] > d[densest]) densest = c;
                            var ci = g.Index(
                                Mathf.Min(cx + CornerOffsets[c, 0], g.SizeX - 1),
                                Mathf.Min(cy + CornerOffsets[c, 1], g.SizeY - 1),
                                Mathf.Min(cz + CornerOffsets[c, 2], g.SizeZ - 1));
                            var m = g.Material[ci];
                            var wgt = d[c] + 8f; // air corners still count a little (exposed surfaces keep their layer)
                            lw[Mathf.Min(m, lw.Length - 1)] += wgt;
                            if ((g.Loose[ci] & GroundFlags.Loose) != 0) looseW += wgt;
                            if ((g.Loose[ci] & GroundFlags.Stable) != 0) stableW += wgt;
                            total += wgt;
                        }

                        var inv = 1f / Mathf.Max(total, 1e-3f);

                        var di = g.Index(
                            Mathf.Min(cx + CornerOffsets[densest, 0], g.SizeX - 1),
                            Mathf.Min(cy + CornerOffsets[densest, 1], g.SizeY - 1),
                            Mathf.Min(cz + CornerOffsets[densest, 2], g.SizeZ - 1));
                        var mi = g.Material[di];
                        if (detail > 0f && !SurfaceRelax.OnBorder(cx, cz, g.SizeX, g.SizeZ)) // the rim stays on the boundary line
                        {
                            Unity.Mathematics.float3 p = cell + local, nn = normal;
                            TerrainDetail.ApplyInCell(ref p, ref nn, detail * TerrainDetail.Amplitude(looseW * inv), new Unity.Mathematics.int3(cx, cy, cz));
                            p = SurfaceRelax.Hold(p, new Unity.Mathematics.int3(cx, cy, cz), rl.w); // (thin ground stays the right way out)
                            cell = (Vector3)p - local;
                            normal = nn;
                        }

                        vertexCache[CacheIndex(cx - cx0 + 1, cy - cy0 + 1, cz - cz0 + 1, span)] = buffers.Vertices.Count;
                        KeptCache[CacheIndex(cx - cx0 + 1, cy - cy0 + 1, cz - cz0 + 1, span)] = VoxelGrid.KeptVertex(cell + local, cx, cy, cz);
                        buffers.Vertices.Add((cell + local - origin) * vs);
                        buffers.Normals.Add(normal);
                        // Colour alpha = how loose (poured / slid) the ground here is: the shader turns it into a spoil-heap look.
                        var col = materialColors[Mathf.Min(mi, materialColors.Length - 1)];
                        col.a = TerrainDetail.LooseByte(looseW * inv);
                        col.r = TerrainDetail.LooseByte(stableW * inv);
                        buffers.Colors.Add(col);
                        buffers.WeightsA.Add(new Vector4(lw[0] * inv, lw[1] * inv, lw[2] * inv, lw[3] * inv));
                        buffers.WeightsB.Add(new Vector4(lw[4] * inv, lw[5] * inv, lw[6] * inv, lw[7] * inv));
                        // A rim vertex is followed by its flange vertex (index + 1): see pass 3.
                        var flange = SurfaceRelax.BorderFlange(cx, cz, g.SizeX, g.SizeZ);
                        if (flange.y != 0f)
                        {
                            buffers.Vertices.Add((cell + local + new Vector3(flange.x, flange.y, flange.z) - origin) * vs);
                            buffers.Normals.Add(normal);
                            buffers.Colors.Add(col);
                            buffers.WeightsA.Add(buffers.WeightsA[buffers.WeightsA.Count - 1]);
                            buffers.WeightsB.Add(buffers.WeightsB[buffers.WeightsB.Count - 1]);
                        }
                    }
                }
            }

            relaxed.Dispose();

            // Pass 2: a quad for every grid edge (owned by this chunk) that changes sign.
            for (var y = cy0; y < cy0 + size && y < g.SizeY; y++)
            for (var z = cz0; z < cz0 + size && z < g.SizeZ; z++)
            for (var x = cx0; x < cx0 + size && x < g.SizeX; x++)
            {
                var s0 = g.IsSolid(x, y, z);

                // X edge: (x,y,z)-(x+1,y,z), cells around it in the YZ plane.
                if (x + 1 < g.SizeX && y >= 1 && z >= 1 && y <= g.SizeY - 2 && z <= g.SizeZ - 2 && s0 != g.IsSolid(x + 1, y, z))
                {
                    EmitQuad(buffers, vertexCache, span, cx0, cy0, cz0,
                        x, y - 1, z - 1, x, y, z - 1, x, y, z, x, y - 1, z, s0, 0);
                }

                // Y edge: cells around it in the ZX plane.
                if (y + 1 < g.SizeY && x >= 1 && z >= 1 && x <= g.SizeX - 2 && z <= g.SizeZ - 2 && s0 != g.IsSolid(x, y + 1, z))
                {
                    EmitQuad(buffers, vertexCache, span, cx0, cy0, cz0,
                        x - 1, y, z - 1, x - 1, y, z, x, y, z, x, y, z - 1, s0, 1);
                }

                // Z edge: cells around it in the XY plane.
                if (z + 1 < g.SizeZ && x >= 1 && y >= 1 && x <= g.SizeX - 2 && y <= g.SizeY - 2 && s0 != g.IsSolid(x, y, z + 1))
                {
                    EmitQuad(buffers, vertexCache, span, cx0, cy0, cz0,
                        x - 1, y - 1, z, x, y - 1, z, x, y, z, x - 1, y, z, s0, 2);
                }
            }

            // Pass 3: along the field boundary the rim turns down and out, under the ground outside (SurfaceRelax.BorderFlange).
            // Same order as SurfaceNetsJob.
            for (var cy = Mathf.Max(cy0, 0); cy < cy0 + size && cy <= g.SizeY - 2; cy++)
            {
                for (var side = 0; side < 2; side++)
                {
                    var cx = side == 0 ? 0 : g.SizeX - 2;
                    if (cx < cx0 || cx >= cx0 + size) continue;
                    for (var cz = Mathf.Max(cz0 - 1, 0); cz <= cz0 + size - 2 && cz <= g.SizeZ - 3; cz++)
                    {
                        EmitFlange(buffers, vertexCache[CacheIndex(cx - cx0 + 1, cy - cy0 + 1, cz - cz0 + 1, span)],
                            vertexCache[CacheIndex(cx - cx0 + 1, cy - cy0 + 1, cz + 1 - cz0 + 1, span)], side == 0);
                    }
                }

                for (var side = 0; side < 2; side++)
                {
                    var cz = side == 0 ? 0 : g.SizeZ - 2;
                    if (cz < cz0 || cz >= cz0 + size) continue;
                    for (var cx = Mathf.Max(cx0 - 1, 0); cx <= cx0 + size - 2 && cx <= g.SizeX - 3; cx++)
                    {
                        EmitFlange(buffers, vertexCache[CacheIndex(cx - cx0 + 1, cy - cy0 + 1, cz - cz0 + 1, span)],
                            vertexCache[CacheIndex(cx + 1 - cx0 + 1, cy - cy0 + 1, cz - cz0 + 1, span)], side == 1);
                    }
                }
            }
        }

        /// <summary>The strip between two neighbouring rim vertices and their flange vertices (each rim vertex's index + 1), facing up.</summary>
        private static void EmitFlange(MeshBuffers buffers, int va, int vb, bool flip)
        {
            if (va < 0 || vb < 0) return;
            var t = buffers.Indices;
            if (flip)
            {
                t.Add(va); t.Add(vb + 1); t.Add(vb);
                t.Add(va); t.Add(va + 1); t.Add(vb + 1);
            }
            else
            {
                t.Add(va); t.Add(vb); t.Add(vb + 1);
                t.Add(va); t.Add(vb + 1); t.Add(va + 1);
            }
        }

        private static readonly float[] Corners = new float[8];
        /// <summary>Each cached vertex as <see cref="VoxelGrid.NativeVertex"/> keeps it (grid space): how its quads are cut.</summary>
        private static Unity.Mathematics.float3[] KeptCache = new Unity.Mathematics.float3[0];
        private static readonly float[] LayerWeights = new float[8];

        public static int CacheSize(int chunkSize) => (chunkSize + 1) * (chunkSize + 1) * (chunkSize + 1);

        private static int CacheIndex(int lx, int ly, int lz, int span) => (ly * span + lz) * span + lx;

        /// <summary>
        /// Cells c0..c3 wind so that Cross(c1-c0, c2-c0) points along +axis (the outside if the edge's lower point is
        /// solid); cut and faced as SurfaceNetsJob does it (<see cref="VoxelGrid.QuadCut"/>).
        /// </summary>
        private static void EmitQuad(MeshBuffers b, int[] cache, int span, int cx0, int cy0, int cz0,
            int ax, int ay, int az, int bx, int by, int bz, int cx, int cy, int cz, int dx, int dy, int dz,
            bool lowerSolid, int axis)
        {
            int ia = CacheIndex(ax - cx0 + 1, ay - cy0 + 1, az - cz0 + 1, span), ib = CacheIndex(bx - cx0 + 1, by - cy0 + 1, bz - cz0 + 1, span);
            int ic = CacheIndex(cx - cx0 + 1, cy - cy0 + 1, cz - cz0 + 1, span), id = CacheIndex(dx - cx0 + 1, dy - cy0 + 1, dz - cz0 + 1, span);
            var va = cache[ia];
            var vb = cache[ib];
            var vc = cache[ic];
            var vd = cache[id];
            if (va < 0 || vb < 0 || vc < 0 || vd < 0) return;

            Unity.Mathematics.float3 ka = KeptCache[ia], kb = KeptCache[ib], kc = KeptCache[ic], kd = KeptCache[id];
            var cut = VoxelGrid.QuadCut(ka, kb, kc, kd, axis, new Unity.Mathematics.int3(cx, cy, cz), out var squashed);
            var turned = squashed != 0 && Unity.Mathematics.math.dot(VoxelGrid.SquashedNormal(ka, kb, kc, kd, cut, squashed),
                b.Normals[va] + b.Normals[vb] + b.Normals[vc] + b.Normals[vd]) < 0f;
            VoxelGrid.Windings(ka, kb, kc, kd, cut, squashed, lowerSolid, turned, out var first, out var second);
            if ((cut & VoxelGrid.QuadOtherDiagonal) != 0)
            {
                Triangle(b, va, vb, vd, first);
                Triangle(b, vb, vc, vd, second);
            }
            else
            {
                Triangle(b, va, vb, vc, first);
                Triangle(b, va, vc, vd, second);
            }
        }

        /// <summary>A triangle wound as given (its front to +axis), or turned round.</summary>
        private static void Triangle(MeshBuffers b, int p, int q, int r, bool asGiven)
        {
            b.Indices.Add(p);
            b.Indices.Add(asGiven ? q : r);
            b.Indices.Add(asGiven ? r : q);
        }
    }
}
