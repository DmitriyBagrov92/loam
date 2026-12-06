using UnityEngine;

namespace Loam
{
    /// <summary>
    /// How much of a column's turf is still to be seen. The lawn is gone where its ground was dug, blasted or broken up;
    /// where ground was only laid on top of it (a poured load, clods going into the ground) it goes by degrees — a
    /// sprinkle of soil leaves grass showing through, <see cref="CoverUnits"/> of it hide the lawn. (It used to go at the
    /// first clod: a patch of bare soil the size of the column appeared at once under a heap that had hardly begun.)
    /// </summary>
    public static class TurfCover
    {
        /// <summary>Loose ground on top of a column that hides its lawn altogether (density units; 255 = a 0.5 m cell, so ≈ 9 cm).</summary>
        public const int CoverUnits = 48;

        /// <summary>255 = untouched turf, 0 = none left; in between, soil sprinkled over grass.</summary>
        public static byte Intact(VoxelGrid g, int x, int z)
        {
            var h = g.Surface[z * g.SizeX + x];
            var top = Mathf.FloorToInt(h);
            var extra = 0;
            for (var y = top - 1; y <= top + 2; y++)
            {
                if (y < 0 || y >= g.SizeY) continue;
                var i = g.Index(x, y, z);
                var d = g.Density[i] - VoxelGrid.SurfaceDensity(h, y);
                if (d < -4) return 0; // its ground was taken
                var loose = GroundFlags.IsLoose(g.Loose[i]) && g.Density[i] > 0;
                if (d > 4 || (d > 0 && loose)) extra += d; // ground laid on it (however little)
                else if (loose) return 0; // its own ground broken up where it lay, nothing added
            }

            return (byte)Mathf.RoundToInt(255f * (1f - Mathf.Clamp01(extra / (float)CoverUnits)));
        }
    }
}
