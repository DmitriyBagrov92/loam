namespace Loam.Tests
{
    /// <summary>
    /// A clod's own number, for a test that follows it from frame to frame (the pool is compacted in every one: a place in it is not a clod). It stands, less than 0, in the speed the clod is to be thrown
    /// back with (<see cref="SoilParticle.Bounce"/>), which is only ever more than that: the solver passes over it, whatever the clod does. One that hits the ground hard loses it, and gets another.
    /// </summary>
    internal static class GrainNames
    {
        /// <summary>0: it has none yet.</summary>
        public static int Of(in SoilParticle p) => p.Bounce < 0f ? (int)-p.Bounce : 0;

        public static void Give(ref SoilParticle p, int name) => p.Bounce = -name;
    }
}
