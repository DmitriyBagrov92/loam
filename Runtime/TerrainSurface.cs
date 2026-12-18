using Unity.Collections;
using Unity.Mathematics;

namespace Loam
{
    /// <summary>
    /// Where the terrain mesh puts the vertex of a surface cell — the same arithmetic as <see cref="SurfaceNetsJob"/> and
    /// <see cref="SurfaceNetsMesher"/> (relaxed Surface Nets position, then the small relief of <see cref="TerrainDetail"/>
    /// along the cell's normal, kept in the cell). The liquid uses it to stand on exactly the ground that is drawn
    /// (<see cref="LiquidGroundJob"/>); a test holds the two to the mesher's output.
    /// </summary>
    public static class TerrainSurface
    {
        /// <summary>
        /// Vertex of the dual cell <paramref name="c"/> (its corners are the voxels c … c + 1) in grid units (voxels), given its
        /// relaxed offset and its w from <see cref="SurfaceRelax.Vertices"/>.
        /// </summary>
        public static float3 Vertex(NativeArray<byte> density, NativeArray<byte> loose, int sizeX, int sizeY, int sizeZ, int3 c,
            float4 relaxed, float detail) =>
            SurfaceRelax.Hold(Detailed(density, loose, sizeX, sizeY, sizeZ, c, relaxed.xyz, detail), c, relaxed.w);

        /// <summary>
        /// Vertex of the dual cell <paramref name="c"/> given only its relaxed offset: thin ground's vertices are not held on
        /// their sides as the meshers hold them (<see cref="SurfaceRelax.Hold"/>) — pass the relaxed float4 instead.
        /// </summary>
        [System.Obsolete("Pass the relaxed float4 from SurfaceRelax.Vertices: its w holds thin ground's vertices on their sides, as the meshers do.")]
        public static float3 Vertex(NativeArray<byte> density, NativeArray<byte> loose, int sizeX, int sizeY, int sizeZ, int3 c,
            float3 relaxed, float detail) => Detailed(density, loose, sizeX, sizeY, sizeZ, c, relaxed, detail);

        private static float3 Detailed(NativeArray<byte> density, NativeArray<byte> loose, int sizeX, int sizeY, int sizeZ, int3 c,
            float3 relaxed, float detail)
        {
            var p = new float3(c) + relaxed;
            if (detail <= 0f || SurfaceRelax.OnBorder(c.x, c.z, sizeX, sizeZ)) return p;

            // Corner densities (corner k: x = bit 0, y = bit 1, z = bit 2), the gradient over the cell and a wider one.
            var d = new float4x2();
            var densest = 0;
            for (var k = 0; k < 8; k++)
            {
                var v = (float)Sample(density, sizeX, sizeY, sizeZ, c.x + (k & 1), c.y + ((k >> 1) & 1), c.z + ((k >> 2) & 1));
                d[k >> 2][k & 3] = v;
                if (v > d[densest >> 2][densest & 3]) densest = k;
            }

            var gx = (d[0][1] + d[0][3] + d[1][1] + d[1][3]) - (d[0][0] + d[0][2] + d[1][0] + d[1][2]);
            var gy = (d[0][2] + d[0][3] + d[1][2] + d[1][3]) - (d[0][0] + d[0][1] + d[1][0] + d[1][1]);
            var gz = (d[1][0] + d[1][1] + d[1][2] + d[1][3]) - (d[0][0] + d[0][1] + d[0][2] + d[0][3]);
            float wx = 0, wy = 0, wz = 0;
            for (var a = 0; a <= 1; a++)
            for (var b = 0; b <= 1; b++)
            {
                wx += Sample(density, sizeX, sizeY, sizeZ, c.x + 2, c.y + a, c.z + b) - Sample(density, sizeX, sizeY, sizeZ, c.x - 1, c.y + a, c.z + b);
                wy += Sample(density, sizeX, sizeY, sizeZ, c.x + a, c.y + 2, c.z + b) - Sample(density, sizeX, sizeY, sizeZ, c.x + a, c.y - 1, c.z + b);
                wz += Sample(density, sizeX, sizeY, sizeZ, c.x + a, c.y + b, c.z + 2) - Sample(density, sizeX, sizeY, sizeZ, c.x + a, c.y + b, c.z - 1);
            }

            var n = -new float3(gx * 2f + wx, gy * 2f + wy, gz * 2f + wz);
            n = math.lengthsq(n) > 1e-6f ? math.normalize(n) : new float3(0, 1, 0);

            // Loose ground is lumpier — by the share of the cell that is loose (as the meshers weigh it: each corner by
            // its density, air corners a little).
            float total = 0f, looseW = 0f;
            for (var k = 0; k < 8; k++)
            {
                var w = d[k >> 2][k & 3] + 8f;
                total += w;
                var ci = (math.min(c.y + ((k >> 1) & 1), sizeY - 1) * sizeZ + math.min(c.z + ((k >> 2) & 1), sizeZ - 1)) * sizeX
                         + math.min(c.x + (k & 1), sizeX - 1);
                if ((loose[ci] & GroundFlags.Loose) != 0) looseW += w;
            }

            TerrainDetail.ApplyInCell(ref p, ref n, detail * TerrainDetail.Amplitude(looseW / math.max(total, 1e-3f)), c);
            return p;
        }

        private static int Sample(NativeArray<byte> density, int sizeX, int sizeY, int sizeZ, int x, int y, int z)
        {
            if (y < 0) return 255;
            if (y >= sizeY) return 0;
            x = math.clamp(x, 0, sizeX - 1);
            z = math.clamp(z, 0, sizeZ - 1);
            return density[(y * sizeZ + z) * sizeX + x];
        }

        /// <summary>
        /// Height (voxels) of the mesh quad a, b, c, d (in the meshers' order: triangles a-b-c and a-c-d) over the point
        /// (<paramref name="x"/>, <paramref name="z"/>); false when the quad doesn't cover the point.
        /// </summary>
        public static bool Over(float3 a, float3 b, float3 c, float3 d, float x, float z, out float h) =>
            InTriangle(a, b, c, x, z, out h) || InTriangle(a, c, d, x, z, out h);

        /// <summary>
        /// Height (voxels) of the mesh quad a, b, c, d over the point, cut as the meshers cut it (<paramref name="cut"/>:
        /// <see cref="VoxelGrid.QuadCut"/> of the quad's kept vertices — triangles a-b-d and b-c-d where a-c is folded).
        /// </summary>
        public static bool Over(float3 a, float3 b, float3 c, float3 d, int cut, float x, float z, out float h) =>
            (cut & VoxelGrid.QuadOtherDiagonal) != 0
                ? InTriangle(a, b, d, x, z, out h) || InTriangle(b, c, d, x, z, out h)
                : InTriangle(a, b, c, x, z, out h) || InTriangle(a, c, d, x, z, out h);

        /// <summary>
        /// How the meshers cut the quad of the cells <paramref name="ca"/> … <paramref name="cd"/> (vertices a … d, voxels)
        /// round an edge along <paramref name="axis"/>: <see cref="VoxelGrid.QuadCut"/> of their kept vertices.
        /// </summary>
        public static int Cut(float3 a, float3 b, float3 c, float3 d, int3 ca, int3 cb, int3 cc, int3 cd, int axis) =>
            VoxelGrid.QuadCut(VoxelGrid.KeptVertex(a, ca.x, ca.y, ca.z), VoxelGrid.KeptVertex(b, cb.x, cb.y, cb.z),
                VoxelGrid.KeptVertex(c, cc.x, cc.y, cc.z), VoxelGrid.KeptVertex(d, cd.x, cd.y, cd.z), axis, cc, out _);

        public static bool InTriangle(float3 a, float3 b, float3 c, float x, float z, out float h)
        {
            h = 0f;
            var den = (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z);
            if (math.abs(den) < 1e-9f) return false;
            var u = ((b.z - c.z) * (x - c.x) + (c.x - b.x) * (z - c.z)) / den;
            var v = ((c.z - a.z) * (x - c.x) + (a.x - c.x) * (z - c.z)) / den;
            var w = 1f - u - v;
            if (u < -1e-4f || v < -1e-4f || w < -1e-4f) return false;
            h = u * a.y + v * b.y + w * c.y;
            return true;
        }
    }
}
