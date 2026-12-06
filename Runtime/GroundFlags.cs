namespace Loam
{
    /// <summary>
    /// What the per-cell flags byte (<see cref="VoxelGrid.Loose"/>) holds. Saved with the world as it is, so the bits are
    /// fixed: old saves only ever hold 0 or 1.
    /// </summary>
    public static class GroundFlags
    {
        /// <summary>Disturbed ground: poured, slid or broken (crumbly spoil, rubble). It slides and falls like sand.</summary>
        public const byte Loose = 1;
        /// <summary>
        /// Bound by the support spray: it does not fall or slide, and carries what lies on it — a sprayed wall stands, a
        /// sprayed ceiling holds over a gallery. It digs like any ground (digging takes the cell and its spray), and any
        /// ground that moves into or out of the cell is no longer bound.
        /// </summary>
        public const byte Stable = 2;

        public static bool IsLoose(byte flags) => (flags & Loose) != 0;
        public static bool IsStable(byte flags) => (flags & Stable) != 0;

        /// <summary>Does this ground move like sand? Loose ground and granular layers do — unless bound.</summary>
        public static bool IsGranular(byte flags, bool granularLayer) => (flags & Stable) == 0 && ((flags & Loose) != 0 || granularLayer);

        /// <summary>Solid ground that holds its shape: rock that was never broken, or anything bound.</summary>
        public static bool IsRigid(byte density, byte flags, bool granularLayer) =>
            density >= VoxelGrid.Iso && ((flags & Stable) != 0 || ((flags & Loose) == 0 && !granularLayer));
    }
}
