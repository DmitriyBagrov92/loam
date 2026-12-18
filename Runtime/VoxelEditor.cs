using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

namespace Loam
{
    public struct DigResult
    {
        /// <summary>Total density removed (255 ≈ one voxel of ground).</summary>
        public int Removed;
        /// <summary>True if some voxel in range was too hard for the tool.</summary>
        public bool Blocked;
        /// <summary>Hardest material that blocked the dig.</summary>
        public int BlockingHardness;
        /// <summary>Material that lost the most density (for debris color).</summary>
        public int DominantMaterial;
        public Vector3Int Min;
        public Vector3Int Max;

        public bool Changed => Removed > 0;
    }

    /// <summary>Terrain editing operations on a <see cref="VoxelGrid"/>.</summary>
    public static class VoxelEditor
    {
        /// <summary>Border voxels that can never be dug (keeps the mesh closed at the edges).</summary>
        public const int EdgeMargin = 2;

        private static int[] _removedByMaterial = new int[8];

        /// <summary>
        /// Removes density in a sphere. Voxels harder than <paramref name="digPower"/> are untouched;
        /// softer ones dig faster (+35 % per power level above hardness).
        /// </summary>
        public static DigResult DigSphere(VoxelGrid g, Vector3 centerVoxel, float radiusVoxel, float strength,
            int digPower, int[] hardnessByMaterial)
        {
            var result = new DigResult
            {
                Min = new Vector3Int(int.MaxValue, int.MaxValue, int.MaxValue),
                Max = new Vector3Int(int.MinValue, int.MinValue, int.MinValue),
                DominantMaterial = -1,
            };

            // The cut is graded, not all-or-nothing: the ground's density follows the distance to the sphere's wall over a
            // shell half a ramp thick on either side, so the mesh puts the wall on the sphere itself — round, whatever the
            // lattice. (Emptying every cell inside the radius left a staircase of cubes.)
            var reach = radiusVoxel + CarveRamp * 0.5f;
            var x0 = Mathf.Max(EdgeMargin, Mathf.FloorToInt(centerVoxel.x - reach));
            var x1 = Mathf.Min(g.SizeX - 1 - EdgeMargin, Mathf.CeilToInt(centerVoxel.x + reach));
            var y0 = Mathf.Max(EdgeMargin, Mathf.FloorToInt(centerVoxel.y - reach));
            var y1 = Mathf.Min(g.SizeY - 1, Mathf.CeilToInt(centerVoxel.y + reach));
            var z0 = Mathf.Max(EdgeMargin, Mathf.FloorToInt(centerVoxel.z - reach));
            var z1 = Mathf.Min(g.SizeZ - 1 - EdgeMargin, Mathf.CeilToInt(centerVoxel.z + reach));

            var r2 = radiusVoxel * radiusVoxel;
            if (_removedByMaterial.Length < hardnessByMaterial.Length) _removedByMaterial = new int[hardnessByMaterial.Length];
            var removedByMaterial = _removedByMaterial;
            System.Array.Clear(removedByMaterial, 0, removedByMaterial.Length);

            for (var y = y0; y <= y1; y++)
            for (var z = z0; z <= z1; z++)
            for (var x = x0; x <= x1; x++)
            {
                var dx = x - centerVoxel.x;
                var dy = y - centerVoxel.y;
                var dz = z - centerVoxel.z;
                var d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > reach * reach) continue;

                var i = g.Index(x, y, z);
                var density = g.Density[i];
                // What this cell may keep: nothing well inside the sphere, all of it well outside, graded across its wall.
                var keep = CarveTarget(Mathf.Sqrt(d2) - radiusVoxel);
                if (density <= keep) continue;

                var mat = g.Material[i];
                var hardness = hardnessByMaterial[mat];
                if (hardness > digPower)
                {
                    if (d2 <= r2)
                    {
                        result.Blocked = true;
                        if (hardness > result.BlockingHardness) result.BlockingHardness = hardness;
                    }

                    continue;
                }

                var falloff = Mathf.Max(1f - d2 / r2, 0.25f);
                var power = 1f + 0.35f * (digPower - hardness);
                var remove = Mathf.Min(density - keep, Mathf.CeilToInt(strength * falloff * power));
                if (remove <= 0) continue;

                g.Density[i] = (byte)(density - remove);
                if (density == remove) g.Loose[i] = 0; // nothing left: no loose or bound ground here either
                result.Removed += remove;
                removedByMaterial[mat] += remove;
                result.Min = Vector3Int.Min(result.Min, new Vector3Int(x, y, z));
                result.Max = Vector3Int.Max(result.Max, new Vector3Int(x, y, z));
            }

            result.DominantMaterial = Dominant(removedByMaterial, hardnessByMaterial.Length);
            return result;
        }

        /// <summary>
        /// Explosion: clears a sphere (or a cone along <paramref name="direction"/> when <paramref name="coneAngleDeg"/> &gt; 0)
        /// regardless of dig power, up to <paramref name="maxHardness"/>. The inner ~75 % is cleared completely, the rim
        /// is softened. Voxels within <paramref name="protectRadius"/> (XZ) of <paramref name="protectCenter"/> are spared.
        /// </summary>
        public static DigResult Blast(VoxelGrid g, Vector3 centerVoxel, float radiusVoxel, int maxHardness, Vector3 direction,
            float coneAngleDeg, int[] hardnessByMaterial, Vector2 protectCenter = default, float protectRadius = 0f)
        {
            var result = new DigResult
            {
                Min = new Vector3Int(int.MaxValue, int.MaxValue, int.MaxValue),
                Max = new Vector3Int(int.MinValue, int.MinValue, int.MinValue),
                DominantMaterial = -1,
            };

            var useCone = coneAngleDeg > 0f && direction.sqrMagnitude > 1e-6f;
            var dir = useCone ? direction.normalized : Vector3.zero;
            var cosCone = Mathf.Cos(coneAngleDeg * Mathf.Deg2Rad);
            var x0 = Mathf.Max(EdgeMargin, Mathf.FloorToInt(centerVoxel.x - radiusVoxel));
            var x1 = Mathf.Min(g.SizeX - 1 - EdgeMargin, Mathf.CeilToInt(centerVoxel.x + radiusVoxel));
            var y0 = Mathf.Max(EdgeMargin, Mathf.FloorToInt(centerVoxel.y - radiusVoxel));
            var y1 = Mathf.Min(g.SizeY - 1, Mathf.CeilToInt(centerVoxel.y + radiusVoxel));
            var z0 = Mathf.Max(EdgeMargin, Mathf.FloorToInt(centerVoxel.z - radiusVoxel));
            var z1 = Mathf.Min(g.SizeZ - 1 - EdgeMargin, Mathf.CeilToInt(centerVoxel.z + radiusVoxel));
            var r2 = radiusVoxel * radiusVoxel;
            var p2 = protectRadius * protectRadius;

            if (_removedByMaterial.Length < hardnessByMaterial.Length) _removedByMaterial = new int[hardnessByMaterial.Length];
            System.Array.Clear(_removedByMaterial, 0, _removedByMaterial.Length);

            for (var y = y0; y <= y1; y++)
            for (var z = z0; z <= z1; z++)
            for (var x = x0; x <= x1; x++)
            {
                var offset = new Vector3(x - centerVoxel.x, y - centerVoxel.y, z - centerVoxel.z);
                var d2 = offset.sqrMagnitude;
                if (d2 > r2) continue;
                if (useCone && d2 > 1f && Vector3.Dot(offset, dir) < cosCone * Mathf.Sqrt(d2)) continue;
                if (p2 > 0f)
                {
                    var px = x - protectCenter.x;
                    var pz = z - protectCenter.y;
                    if (px * px + pz * pz < p2) continue;
                }

                var i = g.Index(x, y, z);
                var density = g.Density[i];
                if (density == 0) continue;
                var mat = g.Material[i];
                var hardness = hardnessByMaterial[mat];
                if (hardness > maxHardness)
                {
                    result.Blocked = true;
                    if (hardness > result.BlockingHardness) result.BlockingHardness = hardness;
                    continue;
                }

                var t = Mathf.Sqrt(d2) / radiusVoxel;
                // The crater's wall is graded like a dug one: a bowl, not a staircase of emptied cells.
                var keep = CarveTarget(Mathf.Sqrt(d2) - radiusVoxel * BlastWall);
                if (density <= keep) continue;
                var remove = Mathf.Min(density - keep, Mathf.CeilToInt(1100f * (1f - t * t))); // >= 255 for t < ~0.88
                if (remove <= 0) continue;
                g.Density[i] = (byte)(density - remove);
                if (density == remove) g.Loose[i] = 0; // nothing left: no loose or bound ground here either
                result.Removed += remove;
                _removedByMaterial[mat] += remove;
                result.Min = Vector3Int.Min(result.Min, new Vector3Int(x, y, z));
                result.Max = Vector3Int.Max(result.Max, new Vector3Int(x, y, z));
            }

            result.DominantMaterial = Dominant(_removedByMaterial, hardnessByMaterial.Length);
            return result;
        }

        /// <summary>
        /// A tool scoop: an ellipsoid along <paramref name="axis"/> (half-width <paramref name="halfWidth"/>, half-depth
        /// <paramref name="halfDepth"/>, voxel units). Removes at most <paramref name="budget"/> density units (the tool's
        /// scoop volume): if more ground is in reach, every cell gives up the same fraction, so the bite keeps its shape.
        /// Ground harder than <paramref name="digPower"/> is untouched. <paramref name="removedByMaterial"/> receives what
        /// came out (density units per material) — it goes into the robot's hopper.
        /// </summary>
        public static DigResult Scoop(VoxelGrid g, Vector3 centerVoxel, Vector3 axis, float halfWidth, float halfDepth, int budget,
            int digPower, int[] hardnessByMaterial, int[] removedByMaterial)
        {
            var result = new DigResult
            {
                Min = new Vector3Int(int.MaxValue, int.MaxValue, int.MaxValue),
                Max = new Vector3Int(int.MinValue, int.MinValue, int.MinValue),
                DominantMaterial = -1,
            };
            System.Array.Clear(removedByMaterial, 0, removedByMaterial.Length);
            axis = axis.sqrMagnitude > 1e-6f ? axis.normalized : Vector3.down;
            var reach = Mathf.Max(halfWidth, halfDepth) + RimRadius + CarveRamp; // + the rim fillet and the soft shell
            var x0 = Mathf.Max(EdgeMargin, Mathf.FloorToInt(centerVoxel.x - reach));
            var x1 = Mathf.Min(g.SizeX - 1 - EdgeMargin, Mathf.CeilToInt(centerVoxel.x + reach));
            var y0 = Mathf.Max(EdgeMargin, Mathf.FloorToInt(centerVoxel.y - reach));
            var y1 = Mathf.Min(g.SizeY - 1, Mathf.CeilToInt(centerVoxel.y + reach));
            var z0 = Mathf.Max(EdgeMargin, Mathf.FloorToInt(centerVoxel.z - reach));
            var z1 = Mathf.Min(g.SizeZ - 1 - EdgeMargin, Mathf.CeilToInt(centerVoxel.z + reach));
            var invW2 = 1f / (halfWidth * halfWidth);
            var invD2 = 1f / (halfDepth * halfDepth);

            // Carve a smooth ellipsoid (signed-distance density, one-voxel soft shell) sized so it removes about the volume
            // budget: a rounded scoop-shaped hollow instead of whole voxels popping out (which left a blocky staircase).
            Candidates.Clear();
            var minRadius = Mathf.Min(halfWidth, halfDepth);
            // Candidates out to where the rim fillet + soft ramp end (in normalised ellipsoid units, squared).
            var limit = Mathf.Pow(1f + (RimRadius + CarveRamp * 0.5f + 0.4f) / Mathf.Max(minRadius, 0.5f), 2f);
            for (var y = y0; y <= y1; y++)
            for (var z = z0; z <= z1; z++)
            for (var x = x0; x <= x1; x++)
            {
                var w = Weight(g, x, y, z, centerVoxel, axis, invW2, invD2, digPower, hardnessByMaterial, ref result, out var i, out var e, limit);
                if (w <= 0f) continue;
                var old = g.Density[i];
                var gradient = Gradient(g, x, y, z);
                var o = new Vector3(x - centerVoxel.x, y - centerVoxel.y, z - centerVoxel.z);
                var along = Vector3.Dot(o, axis);
                Candidates.Add(new Candidate
                {
                    Index = i, X = x, Y = y, Z = z,
                    Across = (o.sqrMagnitude - along * along) * invW2, Along = along / halfDepth,
                    // Saturated cells: depth unknown (deep), the new ramp takes the carve's slope.
                    Ramp = old >= 255 ? CarveSlope : Mathf.Max(gradient, MinSlope),
                    Depth = old >= 255 ? 8f : (old - 127.5f) / Mathf.Max(gradient, MinSlope),
                });
            }

            if (Candidates.Count == 0) return result;

            // Too much ground in reach: pull the bite back out along its axis (same width, shallower) until the carved
            // volume matches the budget. A shovel skims a wide shallow dish; shrinking the ellipsoid instead left a dent
            // narrower than a voxel — a square pit with diagonal creases on the 0.5 m grid.
            float lo = 0f, hi = MaxPullBack;
            if (Removal(g, 0f, minRadius) > budget)
            {
                for (var it = 0; it < 10; it++)
                {
                    var mid = (lo + hi) * 0.5f;
                    if (Removal(g, mid, minRadius) > budget) lo = mid;
                    else hi = mid;
                }
            }
            else hi = 0f;

            var pull = hi;
            foreach (var c in Candidates)
            {
                var d = g.Density[c.Index];
                var target = Carved(d, c, pull, minRadius);
                if (target >= d) continue;
                var remove = d - target;
                g.Density[c.Index] = (byte)target;
                if (target == 0) g.Loose[c.Index] = 0;
                result.Removed += remove;
                removedByMaterial[g.Material[c.Index]] += remove;
                result.Min = Vector3Int.Min(result.Min, new Vector3Int(c.X, c.Y, c.Z));
                result.Max = Vector3Int.Max(result.Max, new Vector3Int(c.X, c.Y, c.Z));
            }

            result.DominantMaterial = Dominant(removedByMaterial, hardnessByMaterial.Length);
            return result;
        }

        private struct Candidate
        {
            public int Index, X, Y, Z;
            /// <summary>Normalised ellipsoid coordinates: squared distance across the axis, and distance along it.</summary>
            public float Across, Along;
            /// <summary>Old ground: signed depth below its surface (voxels, + = inside) and its density slope per voxel.</summary>
            public float Depth, Ramp;
        }

        private static readonly System.Collections.Generic.List<Candidate> Candidates = new System.Collections.Generic.List<Candidate>(1024);

        /// <summary>
        /// Width (voxels) of the density ramp across a carved surface. Natural ground ramps over ~4 voxels
        /// (WorldGenerator.SurfaceSharpness); a one-voxel ramp made the bite a near-binary step whose intersection with the
        /// surrounding ground (and with the previous bite) became a hard crease in the mesh — "angular" dents.
        /// </summary>
        private const float CarveRamp = 2.2f;
        /// <summary>Where a blast's crater wall stands, as a share of its radius (where the old all-or-nothing blast crossed the iso level).</summary>
        private const float BlastWall = 0.94f;

        /// <summary>
        /// Density a cell may keep at a signed distance (voxels, + outside) from the wall of a cut: 0 well inside, 255 well
        /// outside, the iso level on the wall itself, graded at the same slope a scoop leaves.
        /// </summary>
        public static byte CarveTarget(float signedDistance) =>
            (byte)Mathf.Clamp(Mathf.RoundToInt(127.5f + signedDistance * CarveSlope), 0, 255);

        private const float CarveSlope = 255f / CarveRamp;

        /// <summary>Lowest density slope (per voxel) trusted when turning old density into a distance to its surface.</summary>
        private const float MinSlope = 32f;

        /// <summary>
        /// Radius (voxels) of the rounded fillet where a full-size bite meets the old ground. The lip of a hole crumbles
        /// into the scoop instead of staying a sharp fold: the edge of a dug hole is a curve about 0.7 m across, like soil,
        /// not the crease two intersecting surfaces leave (the old density-space blend rounded only ~0.15 m — invisible on a
        /// 0.5 m grid). Scales with the bite, so a tiny bite stays tiny and the volume budget still holds.
        /// </summary>
        private const float RimRadius = 1.4f;

        /// <summary>How far (in half-depths) a budget-limited bite may be pulled back out of the ground.</summary>
        private const float MaxPullBack = 1.6f;

        /// <summary>
        /// New density of a cell: the old ground and the bite intersected in distance space with a rounded (circular)
        /// fillet — a real rounded rim of <see cref="RimRadius"/> at the lip and between bites, whatever the two density
        /// slopes are. Cells the bite and its fillet don't reach keep their density exactly.
        /// </summary>
        private static int Carved(byte old, in Candidate c, float pull, float minRadius)
        {
            var along = c.Along + pull;                          // the bite pulled back out of the ground by `pull`
            var a = c.Depth;                                     // depth inside the old ground
            var b = (Mathf.Sqrt(c.Across + along * along) - 1f) * minRadius; // depth outside the bite (≈ signed distance, voxels)
            var r = RimRadius * Mathf.Clamp01((MaxPullBack - pull) * 1.5f);
            // Rounded union of the two "air" regions = rounded intersection of the two solids (Quilez opUnionRound on depths).
            var ra = Mathf.Max(r - a, 0f);
            var rb = Mathf.Max(r - b, 0f);
            var depth = Mathf.Max(r, Mathf.Min(a, b)) - Mathf.Sqrt(ra * ra + rb * rb);
            if (depth >= a - 0.01f) return old;
            var target = 127.5f + depth * c.Ramp;
            return Mathf.Clamp(Mathf.RoundToInt(Mathf.Min(target, old)), 0, 255);
        }

        /// <summary>Density slope (per voxel) of the old ground at a cell: central differences.</summary>
        private static float Gradient(VoxelGrid g, int x, int y, int z)
        {
            var gx = Sample(g, x + 1, y, z) - Sample(g, x - 1, y, z);
            var gy = Sample(g, x, y + 1, z) - Sample(g, x, y - 1, z);
            var gz = Sample(g, x, y, z + 1) - Sample(g, x, y, z - 1);
            return 0.5f * Mathf.Sqrt(gx * gx + gy * gy + gz * gz);
        }

        private static float Sample(VoxelGrid g, int x, int y, int z)
        {
            if (y < 0) return 255f;
            if (y >= g.SizeY) return 0f;
            return g.Density[g.Index(Mathf.Clamp(x, 0, g.SizeX - 1), y, Mathf.Clamp(z, 0, g.SizeZ - 1))];
        }

        private static int Removal(VoxelGrid g, float pull, float minRadius)
        {
            var sum = 0;
            foreach (var c in Candidates)
            {
                var d = g.Density[c.Index];
                var t = Carved(d, c, pull, minRadius);
                if (t < d) sum += d - t;
            }

            return sum;
        }

        private static float Weight(VoxelGrid g, int x, int y, int z, Vector3 c, Vector3 axis, float invW2, float invD2, int digPower,
            int[] hardnessByMaterial, ref DigResult result, out int i, out float e, float limit = 1f)
        {
            i = g.Index(x, y, z);
            e = 1f;
            if (g.Density[i] == 0) return 0f;
            var o = new Vector3(x - c.x, y - c.y, z - c.z);
            var along = Vector3.Dot(o, axis);
            var across2 = o.sqrMagnitude - along * along;
            e = across2 * invW2 + along * along * invD2;
            if (e >= limit) return 0f;
            var hardness = hardnessByMaterial[g.Material[i]];
            if (GroundFlags.IsLoose(g.Loose[i])) hardness = 1; // loose rubble is easy to shovel whatever it was
            if (hardness > digPower)
            {
                // Too hard: left untouched. Only the bite itself "clanks" — the soft blending shell around it doesn't.
                if (e < 1f)
                {
                    result.Blocked = true;
                    if (hardness > result.BlockingHardness) result.BlockingHardness = hardness;
                }

                return 0f;
            }

            return Mathf.Clamp01((1f - e) * 2.2f); // flat bottom, soft rim
        }

        private static int Dominant(int[] removedByMaterial, int count)
        {
            var best = 0;
            var dominant = -1;
            for (var m = 0; m < count; m++)
            {
                if (removedByMaterial[m] <= best) continue;
                best = removedByMaterial[m];
                dominant = m;
            }

            return dominant;
        }

        /// <summary>
        /// Adds ground to a cell (a grain landed, soil dumped). Overflow climbs to the cells above (past full or rigid
        /// ground), so mass is never lost; receiving cells become Loose. Touched cells go to <paramref name="touched"/>.
        /// Returns the units that found no room (top of the world).
        /// </summary>
        public static int Deposit(VoxelGrid g, bool[] granular, int cell, byte material, int amount, System.Collections.Generic.List<int> touched)
        {
            g.Decompose(cell, out var x, out var y, out var z);
            for (; amount > 0 && y < g.SizeY - 1; y++)
            {
                var i = g.Index(x, y, z);
                var d = g.Density[i];
                var rigid = GroundFlags.IsRigid(d, g.Loose[i], granular[g.Material[i]]); // rock, or bound ground: what lands on it piles up
                if (rigid || d == 255) continue;
                var add = Mathf.Min(amount, 255 - d);
                if (d < VoxelGrid.Iso) g.Material[i] = material;
                g.Loose[i] = 1;
                g.Density[i] = (byte)(d + add);
                amount -= add;
                touched?.Add(i);
            }

            return amount;
        }

        /// <summary>
        /// Adds loose ground as <see cref="Deposit"/> does, never steeper than its angle of repose: what would stand higher
        /// than <paramref name="reposeTan"/> (rise per column) over the lowest of the four columns beside it runs on down
        /// into that one — as ground poured onto a heap runs down its flank — for up to <paramref name="reach"/> columns.
        /// A heap of grains going into the ground so becomes a mound of the heap's own shape. (Each grain's ground into the
        /// cell under it built a tower where a heap was being poured — 1.5 m of ground under a heap 0.8 m tall — that stood
        /// only while grains lay on it, and came down as a slump when they had gone.) Returns what found no room.
        /// </summary>
        public static int DepositAtRepose(VoxelGrid g, bool[] granular, float reposeTan, int cell, byte material, int amount,
            System.Collections.Generic.List<int> touched, int reach = 8)
        {
            g.Decompose(cell, out var x, out var y, out var z);
            // A column fills from its top ground cell up: one that is not full takes the ground before the soft cell over it
            // (filled over it, the two stood both half full, and the drawn ground over such a pair moves by a decimetre for a
            // few units — Deposit passes cells that are full or rigid on up).
            var at = TopCell(g, x, y, z);
            // Levels in density units (VoxelGrid.ColumnUnits): the rule is counted exactly, the same in every runtime.
            var rise = RiseUnits(reposeTan);
            for (var step = 0; step < reach && amount > 0; step++)
            {
                var level = Units(g, x, y, z);
                var lowest = int.MaxValue;
                int bx = x, bz = z;
                for (var k = 0; k < 4; k++)
                {
                    var nx = x + (k == 0 ? 1 : k == 1 ? -1 : 0);
                    var nz = z + (k == 2 ? 1 : k == 3 ? -1 : 0);
                    if (nx < EdgeMargin || nz < EdgeMargin || nx >= g.SizeX - EdgeMargin || nz >= g.SizeZ - EdgeMargin) continue;
                    var l = Units(g, nx, y, nz);
                    if (l >= lowest || l >= (double)g.CeilingAt(nx, nz) * 255.0) continue; // (a solid box lies over that one: it takes no more)
                    lowest = l;
                    bx = nx;
                    bz = nz;
                }

                // What a solid box over this column (or a cell from it) leaves room for (VoxelGrid.SetSolids).
                var fit = FitUnits(g.CeilingAt(x, z), level);
                if (lowest == int.MaxValue) break;
                var room = Mathf.Min(fit, lowest + rise - level);
                if (room >= amount) break; // it all lies here at its angle
                if (room > 0) amount = amount - room + Deposit(g, granular, at, material, room, touched);
                // The rest runs down into the lower column, onto its ground.
                x = bx;
                z = bz;
                y = Mathf.Clamp(FloorCells(lowest), 1, g.SizeY - 2);
                at = TopCell(g, x, y, z);
            }

            return Deposit(g, granular, at, material, amount, touched);
        }

        /// <summary>
        /// Puts a list of deposits into the grid at once, in their order, each as <see cref="DepositAtRepose"/> puts it — or,
        /// with <paramref name="atRepose"/> off, as <see cref="Deposit"/> does — compiled with Burst: the grid comes out
        /// exactly as from those, one by one. (A heap going into the ground hands over up to a thousand small deposits a step
        /// — 60,000 in the four seconds after a blast — and one by one, the repose rule's look round each column cost more
        /// than the rest of the ground's work.) With <paramref name="bindCoated"/>, a coated deposit binds the ground it
        /// lands in at once (<see cref="GroundFlags.Stable"/>), as the deposits after it find it.
        /// <para>The cells deposit k touched go to <paramref name="touched"/>, from <paramref name="touchedEnd"/>[k − 1] (0
        /// for the first) to <paramref name="touchedEnd"/>[k]; both lists are cleared first. Returns the units that found
        /// no room.</para>
        /// </summary>
        public static unsafe int DepositAll(VoxelGrid g, GroundPalette palette, NativeArray<ParticleDeposit> deposits, bool atRepose,
            NativeList<int> touched, NativeList<int> touchedEnd, bool bindCoated = false, int reach = 8)
        {
            touched.Clear();
            touchedEnd.Clear();
            if (deposits.Length == 0) return 0;
            var kinds = palette.Granular.Length;
            var granular = new NativeArray<byte>(kinds, Allocator.TempJob, NativeArrayOptions.UninitializedMemory);
            var tan = new NativeArray<float>(kinds, Allocator.TempJob, NativeArrayOptions.UninitializedMemory);
            for (var m = 0; m < kinds; m++)
            {
                granular[m] = (byte)(palette.Granular[m] ? 1 : 0);
                tan[m] = palette.Granular[m] ? palette.ReposeTan[m] : GroundPalette.RubbleReposeTan;
            }

            var left = new NativeArray<int>(1, Allocator.TempJob);
            new DepositAllJob
            {
                Density = g.NativeDensity, Material = g.NativeMaterial, Loose = g.NativeLoose, Granular = granular, ReposeTan = tan,
                Ceiling = g.HasCeiling ? (float*)g.NativeCeiling.GetUnsafeReadOnlyPtr() : null,
                Deposits = deposits, Touched = touched, TouchedEnd = touchedEnd, Left = left,
                SizeX = g.SizeX, SizeY = g.SizeY, SizeZ = g.SizeZ, Reach = reach, AtRepose = atRepose, BindCoated = bindCoated,
            }.Run();
            var noRoom = left[0];
            left.Dispose();
            granular.Dispose();
            tan.Dispose();
            return noRoom;
        }

        /// <summary><see cref="Deposit"/> and <see cref="DepositAtRepose"/>, step for step, for a list of deposits.</summary>
        [BurstCompile]
        private unsafe struct DepositAllJob : IJob
        {
            public NativeArray<byte> Density, Material, Loose;
            /// <summary>Per material: 1 when it is granular; the rise per column it stands at.</summary>
            [ReadOnly] public NativeArray<byte> Granular;
            [ReadOnly] public NativeArray<float> ReposeTan;
            /// <summary>How high each column's ground may stand (<see cref="VoxelGrid.NativeCeiling"/>); null: no box lies on the ground.</summary>
            [NativeDisableUnsafePtrRestriction] public float* Ceiling;
            [ReadOnly] public NativeArray<ParticleDeposit> Deposits;
            public NativeList<int> Touched, TouchedEnd;
            public NativeArray<int> Left;
            public int SizeX, SizeY, SizeZ, Reach;
            public bool AtRepose, BindCoated;

            public void Execute()
            {
                var left = 0;
                for (var k = 0; k < Deposits.Length; k++)
                {
                    var d = Deposits[k];
                    var from = Touched.Length;
                    left += AtRepose
                        ? AtReposeOne(d.Cell, d.Material, d.Units, ReposeTan[math.min((int)d.Material, ReposeTan.Length - 1)])
                        : DepositOne(d.Cell, d.Material, d.Units);
                    if (BindCoated && d.Coated)
                        for (var t = from; t < Touched.Length; t++)
                        {
                            var i = Touched[t];
                            if (Density[i] > 0) Loose[i] = (byte)(Loose[i] | GroundFlags.Stable);
                        }

                    TouchedEnd.Add(Touched.Length);
                }

                Left[0] = left;
            }

            private float CeilingAt(int x, int z) => Ceiling == null ? float.PositiveInfinity : Ceiling[z * SizeX + x];

            private int Units(int x, int y, int z) =>
                VoxelGrid.ColumnUnits(Density.AsReadOnlySpan(), SizeX, SizeY, SizeZ, x, z, y, LevelReach);

            /// <summary>As <see cref="Deposit"/>.</summary>
            private int DepositOne(int cell, byte material, int amount)
            {
                var stride = SizeX * SizeZ;
                var y = cell / stride;
                var column = cell - y * stride;
                for (; amount > 0 && y < SizeY - 1; y++)
                {
                    var i = y * stride + column;
                    var d = Density[i];
                    var rigid = GroundFlags.IsRigid(d, Loose[i], Granular[Material[i]] != 0);
                    if (rigid || d == 255) continue;
                    var add = math.min(amount, 255 - d);
                    if (d < VoxelGrid.Iso) Material[i] = material;
                    Loose[i] = 1;
                    Density[i] = (byte)(d + add);
                    amount -= add;
                    Touched.Add(i);
                }

                return amount;
            }

            /// <summary>As <see cref="DepositAtRepose"/>.</summary>
            private int AtReposeOne(int cell, byte material, int amount, float reposeTan)
            {
                var stride = SizeX * SizeZ;
                var y = cell / stride;
                var z = (cell - y * stride) / SizeX;
                var x = cell - y * stride - z * SizeX;
                var at = TopCell(x, y, z);
                var rise = RiseUnits(reposeTan);
                for (var step = 0; step < Reach && amount > 0; step++)
                {
                    var level = Units(x, y, z);
                    var lowest = int.MaxValue;
                    int bx = x, bz = z;
                    for (var k = 0; k < 4; k++)
                    {
                        var nx = x + (k == 0 ? 1 : k == 1 ? -1 : 0);
                        var nz = z + (k == 2 ? 1 : k == 3 ? -1 : 0);
                        if (nx < EdgeMargin || nz < EdgeMargin || nx >= SizeX - EdgeMargin || nz >= SizeZ - EdgeMargin) continue;
                        var l = Units(nx, y, nz);
                        if (l >= lowest || l >= (double)CeilingAt(nx, nz) * 255.0) continue;
                        lowest = l;
                        bx = nx;
                        bz = nz;
                    }

                    var fit = FitUnits(CeilingAt(x, z), level);
                    if (lowest == int.MaxValue) break;
                    var room = math.min(fit, lowest + rise - level);
                    if (room >= amount) break;
                    if (room > 0) amount = amount - room + DepositOne(at, material, room);
                    x = bx;
                    z = bz;
                    y = math.clamp(FloorCells(lowest), 1, SizeY - 2);
                    at = TopCell(x, y, z);
                }

                return DepositOne(at, material, amount);
            }

            /// <summary>As <see cref="VoxelEditor.TopCell"/>.</summary>
            private int TopCell(int x, int y, int z)
            {
                var stride = SizeX * SizeZ;
                var column = z * SizeX + x;
                y = math.clamp(y, 1, SizeY - 2);
                var top = -1;
                if (Density[y * stride + column] >= VoxelGrid.Iso)
                {
                    top = y;
                    for (var k = 0; k < LevelReach && top + 1 <= SizeY - 2 && Density[(top + 1) * stride + column] >= VoxelGrid.Iso; k++) top++;
                }
                else
                {
                    for (var yy = y - 1; yy >= 1 && yy >= y - LevelReach; yy--)
                    {
                        if (Density[yy * stride + column] < VoxelGrid.Iso) continue;
                        top = yy;
                        break;
                    }
                }

                if (top < 0) return math.max(y - LevelReach, 1) * stride + column;
                var i = top * stride + column;
                return Density[i] < 255 ? i : (top + 1) * stride + column;
            }
        }

        /// <summary>How many cells of window it looks up and down from a level for a column's ground.</summary>
        private const int LevelReach = 8;

        /// <summary>The rise of a slope at <paramref name="reposeTan"/> from one column to the next, in density units (down).</summary>
        private static int RiseUnits(float reposeTan) => (int)math.floor((double)reposeTan * 255.0);

        /// <summary>The units a column at <paramref name="level"/> has room for under a box's ceiling (none: no limit).</summary>
        private static int FitUnits(float ceiling, int level) =>
            float.IsPositiveInfinity(ceiling) ? int.MaxValue : math.max(0, (int)math.floor((double)ceiling * 255.0) - level);

        /// <summary>The cell a level in units is in (down, for the levels under the grid too).</summary>
        private static int FloorCells(int units) => units >= 0 ? units / 255 : -((254 - units) / 255);

        /// <summary><see cref="VoxelGrid.ColumnUnits"/> of a column.</summary>
        private static int Units(VoxelGrid g, int x, int y, int z) =>
            VoxelGrid.ColumnUnits(g.Density, g.SizeX, g.SizeY, g.SizeZ, x, z, y, LevelReach);

        /// <summary>The cell ground poured into a column goes into first: its top ground cell, if not full, else the one over it.</summary>
        private static int TopCell(VoxelGrid g, int x, int y, int z)
        {
            // The top of the ground there as ColumnLevel finds it: up while the cells hold ground, else down — never across air.
            y = Mathf.Clamp(y, 1, g.SizeY - 2);
            var top = -1;
            if (g.Density[g.Index(x, y, z)] >= VoxelGrid.Iso)
            {
                top = y;
                for (var k = 0; k < LevelReach && top + 1 <= g.SizeY - 2 && g.Density[g.Index(x, top + 1, z)] >= VoxelGrid.Iso; k++) top++;
            }
            else
            {
                for (var yy = y - 1; yy >= 1 && yy >= y - LevelReach; yy--)
                {
                    if (g.Density[g.Index(x, yy, z)] < VoxelGrid.Iso) continue;
                    top = yy;
                    break;
                }
            }

            if (top < 0) return g.Index(x, Mathf.Max(y - LevelReach, 1), z);
            var i = g.Index(x, top, z);
            return g.Density[i] < 255 ? i : g.Index(x, top + 1, z);
        }

        /// <summary>
        /// Binds (or frees) the ground in a sphere: sets or clears <see cref="GroundFlags.Stable"/> on every cell there that
        /// holds ground, outside the field's edge strip. Returns how many cells changed; <paramref name="touched"/> gets them.
        /// </summary>
        public static int SetStable(VoxelGrid g, Vector3 centerVoxel, float radiusVoxel, bool stable, System.Collections.Generic.List<int> touched)
        {
            var changed = 0;
            var r = Mathf.CeilToInt(radiusVoxel);
            int cx = Mathf.RoundToInt(centerVoxel.x), cy = Mathf.RoundToInt(centerVoxel.y), cz = Mathf.RoundToInt(centerVoxel.z);
            var r2 = radiusVoxel * radiusVoxel;
            for (var y = Mathf.Max(EdgeMargin, cy - r); y <= Mathf.Min(g.SizeY - 1, cy + r); y++)
            for (var z = Mathf.Max(EdgeMargin, cz - r); z <= Mathf.Min(g.SizeZ - 1 - EdgeMargin, cz + r); z++)
            for (var x = Mathf.Max(EdgeMargin, cx - r); x <= Mathf.Min(g.SizeX - 1 - EdgeMargin, cx + r); x++)
            {
                var d = new Vector3(x, y, z) - centerVoxel;
                if (d.sqrMagnitude > r2) continue;
                var i = g.Index(x, y, z);
                if (g.Density[i] == 0 || GroundFlags.IsStable(g.Loose[i]) == stable) continue;
                g.Loose[i] = (byte)(stable ? g.Loose[i] | GroundFlags.Stable : g.Loose[i] & ~GroundFlags.Stable);
                touched?.Add(i);
                changed++;
            }

            return changed;
        }
    }
}
