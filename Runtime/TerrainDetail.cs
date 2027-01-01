using Unity.Mathematics;

namespace Loam
{
    /// <summary>
    /// Small-scale relief for terrain vertices, shared by <see cref="SurfaceNetsJob"/> and <see cref="SurfaceNetsMesher"/>
    /// (keep them identical). A 0.5 m voxel surface reads as smooth polygons; a few centimetres of world-space lumpiness
    /// (stronger on loose, dug or fallen ground) plus the matching normal tilt make cuts and heaps read as crumbly soil.
    /// Deterministic in grid space, so chunk borders stay crack-free.
    /// </summary>
    public static class TerrainDetail
    {
        /// <summary>Displacement in voxels (×0.5 m): natural ground / loose ground.</summary>
        public const float Natural = 0.06f, Loose = 0.16f;

        /// <summary>
        /// The relief of a vertex whose ground is <paramref name="looseShare"/> loose (0..1, the density-weighted share of
        /// its cell's corners — the same number its vertex colour carries): natural ground's, growing to loose ground's
        /// by the time half of it is loose. A share, not a yes-or-no: the relief used to switch with one corner's flag,
        /// so the surface jumped by centimetres in one frame as a heap's first clods went into the lawn.
        /// </summary>
        public static float Amplitude(float looseShare) => math.lerp(Natural, Loose, math.saturate(looseShare * 2f));

        /// <summary>
        /// How near its cell's faces the relief may bring a vertex (cells): <see cref="ApplyInCell"/>.
        /// </summary>
        public const float Margin = 0.02f;

        /// <summary>
        /// <see cref="Apply"/> for the vertex of cell <paramref name="c"/> (<paramref name="cell"/>: where the smoothing put
        /// it, grid space), kept in its cell: the relief reaches no farther than the vertex's room to the cell's nearest
        /// face (less <see cref="Margin"/>) — none for a vertex the smoothing put on a face or out of its cell. What the
        /// meshers draw (and <see cref="TerrainSurface"/> stands on). Pushed past a cell's face, a small step's vertices
        /// crossed each other: its side folded over its top or faced away from a slanting look, and the ground was seen
        /// through (0.3.4: 13–68 of 150 000 rays on a poured heap met a face from behind first). The reach shrinks to
        /// nothing at a face from either side: the surface stays where it was as it rises through a layer of cells (held
        /// to the cell's box instead, a vertex jumped by up to the relief's height as its surface went from one cell into
        /// the next, and a heap's clods lying on it shook).
        /// </summary>
        public static void ApplyInCell(ref float3 cell, ref float3 normal, float amplitude, int3 c)
        {
            var local = cell - c;
            var room = math.cmin(math.min(local, 1f - local)) - Margin;
            Apply(ref cell, ref normal, math.clamp(room, 0f, amplitude));
        }

        /// <summary>
        /// Displaces <paramref name="cell"/> (grid-space vertex) along <paramref name="normal"/> and tilts the normal — out
        /// of its cell too, as far as the relief reaches: the meshers keep it in (<see cref="ApplyInCell"/>).
        /// </summary>
        public static void Apply(ref float3 cell, ref float3 normal, float amplitude)
        {
            if (amplitude <= 0f) return;
            const float e = 0.08f;
            // How high it is here, and a step off along each axis.
            var heights = Heights(new float4(cell.x, cell.x + e, cell.x, cell.x), new float4(cell.y, cell.y, cell.y + e, cell.y), new float4(cell.z, cell.z, cell.z, cell.z + e));
            var h = heights.x;
            var grad = (heights.yzw - h) / e;
            cell += normal * (h * amplitude);
            var tangentGrad = grad - normal * math.dot(grad, normal); // only the in-surface slope tilts the normal
            var n = normal - tangentGrad * amplitude * 1.4f;
            normal = math.lengthsq(n) > 1e-8f ? math.normalize(n) : normal;
        }

        /// <summary>Two octaves of value noise in [-1, 1] (clods ~1 m and crumbs ~0.3 m across), at four places at once.</summary>
        private static float4 Heights(float4 x, float4 y, float4 z) =>
            Values(x * 1.9f, y * 1.9f, z * 1.9f) * 0.65f + Values(x * 5.3f + 17.3f, y * 5.3f + 17.3f, z * 5.3f + 17.3f) * 0.35f;

        // The value at a corner of the noise is math.hash of its three numbers: a sum of each times its own, so the corner beside it has one of these more.
        private const uint HashX = 0x4C7F6DD1u, HashY = 0x4822A3E9u, HashZ = 0xAAC3C25Du, HashAll = 0xD21D0945u;

        private static float4 Values(float4 x, float4 y, float4 z)
        {
            float4 ix = math.floor(x), iy = math.floor(y), iz = math.floor(z);
            float4 fx = x - ix, fy = y - iy, fz = z - iz;
            float4 ux = fx * fx * (3f - 2f * fx), uy = fy * fy * (3f - 2f * fy), uz = fz * fz * (3f - 2f * fz);
            var h = (uint4)(int4)ix * HashX + (uint4)(int4)iy * HashY + (uint4)(int4)iz * HashZ + HashAll;
            var x00 = math.lerp(Value(h), Value(h + HashX), ux);
            var x10 = math.lerp(Value(h + HashY), Value(h + unchecked(HashX + HashY)), ux);
            var x01 = math.lerp(Value(h + HashZ), Value(h + unchecked(HashX + HashZ)), ux);
            var x11 = math.lerp(Value(h + unchecked(HashY + HashZ)), Value(h + unchecked(HashX + HashY + HashZ)), ux);
            return math.lerp(math.lerp(x00, x10, uy), math.lerp(x01, x11, uy), uz);
        }

        private static float4 Value(uint4 hash) => (float4)(hash & 0xFFFFu) / 32767.5f - 1f;

        /// <summary>Loose fraction (0..1) → vertex colour alpha (same rounding in the Burst and managed meshers).</summary>
        public static byte LooseByte(float loose) => (byte)math.clamp((int)(loose * 255f + 0.5f), 0, 255);
    }
}
