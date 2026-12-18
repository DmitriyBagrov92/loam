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
            var h = Height(cell);
            const float e = 0.08f;
            var grad = new float3(Height(cell + new float3(e, 0, 0)) - h, Height(cell + new float3(0, e, 0)) - h,
                Height(cell + new float3(0, 0, e)) - h) / e;
            cell += normal * (h * amplitude);
            var tangentGrad = grad - normal * math.dot(grad, normal); // only the in-surface slope tilts the normal
            var n = normal - tangentGrad * amplitude * 1.4f;
            normal = math.lengthsq(n) > 1e-8f ? math.normalize(n) : normal;
        }

        /// <summary>Two octaves of value noise in [-1, 1] (clods ~1 m and crumbs ~0.3 m across).</summary>
        private static float Height(float3 p) => Value(p * 1.9f) * 0.65f + Value(p * 5.3f + 17.3f) * 0.35f;

        private static float Value(float3 p)
        {
            var i = math.floor(p);
            var f = p - i;
            var u = f * f * (3f - 2f * f);
            var c = (int3)i;
            var x00 = math.lerp(H(c), H(c + new int3(1, 0, 0)), u.x);
            var x10 = math.lerp(H(c + new int3(0, 1, 0)), H(c + new int3(1, 1, 0)), u.x);
            var x01 = math.lerp(H(c + new int3(0, 0, 1)), H(c + new int3(1, 0, 1)), u.x);
            var x11 = math.lerp(H(c + new int3(0, 1, 1)), H(c + new int3(1, 1, 1)), u.x);
            return math.lerp(math.lerp(x00, x10, u.y), math.lerp(x01, x11, u.y), u.z);
        }

        private static float H(int3 c) => (math.hash(c) & 0xFFFF) / 32767.5f - 1f;

        /// <summary>Loose fraction (0..1) → vertex colour alpha (same rounding in the Burst and managed meshers).</summary>
        public static byte LooseByte(float loose) => (byte)math.clamp((int)(loose * 255f + 0.5f), 0, 255);
    }
}
