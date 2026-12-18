using NUnit.Framework;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    public class SoilSimulationTests
    {
        private const byte Soil = 0, Clay = 1, Rock = 2;
        private GroundPalette _palette;
        private VoxelGrid _g;
        private SoilSimulation _sim;

        [SetUp]
        public void SetUp()
        {
            _palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f, CohesionHeight = 0 },
                new GroundMaterial { Name = "Clay", Hardness = 2, Color = Color.red, Granular = true, ReposeAngle = 50f, CohesionHeight = 3 },
                new GroundMaterial { Name = "Rock", Hardness = 3, Color = Color.gray, ReposeAngle = 45f },
                GroundMaterial.Bedrock(Color.black),
            });
            _g = new VoxelGrid(24, 24, 24, 0.5f);
            _sim = new SoilSimulation(_g, _palette);
            // Rock floor: y = 0..2 full.
            for (var y = 0; y <= 2; y++) Fill(0, 23, y, y, 0, 23, Rock);
        }

        [TearDown]
        public void TearDown()
        {
            _sim.Dispose();
            _g.Dispose();
        }

        private void Fill(int x0, int x1, int y0, int y1, int z0, int z1, byte material)
        {
            for (var y = y0; y <= y1; y++)
            for (var z = z0; z <= z1; z++)
            for (var x = x0; x <= x1; x++)
            {
                var i = _g.Index(x, y, z);
                _g.Density[i] = 255;
                _g.Material[i] = material;
            }
        }

        private long TotalMass()
        {
            long m = 0;
            foreach (var d in _g.Density) m += d;
            return m;
        }

        private void Run(float seconds)
        {
            _sim.ActivateRegion(Vector3Int.zero, new Vector3Int(23, 23, 23));
            for (var t = 0f; t < seconds; t += 0.05f) _sim.Step(t);
        }

        /// <summary>Visible surface height: where density crosses the iso level (as the mesher places it).</summary>
        private float ColumnHeight(int x, int z)
        {
            for (var y = 22; y >= 0; y--)
            {
                var d = _g.Density[_g.Index(x, y, z)];
                if (d < VoxelGrid.Iso) continue;
                var up = _g.Density[_g.Index(x, y + 1, z)];
                return y + (VoxelGrid.Iso - 0.5f - d) / (float)(up - d) + 0.5f;
            }

            return 0f;
        }

        [Test]
        public void SoilTower_SpreadsToAngleOfRepose_AndConservesMass()
        {
            Fill(11, 12, 3, 14, 11, 12, Soil); // 2×2 tower, 12 high
            var mass = TotalMass();
            Run(30f);
            Assert.AreEqual(mass, TotalMass(), "ground mass is conserved");
            Assert.Less(ColumnHeight(11, 11), 10f, "tower slumped");
            Assert.AreEqual(0, _sim.ActiveCount, "pile came to rest");
            float sum = 0f;
            var n = 0;
            for (var z = 3; z < 21; z++)
            for (var x = 3; x < 20; x++)
            {
                var a = ColumnHeight(x, z);
                var b = ColumnHeight(x + 1, z);
                var step = Mathf.Abs(a - b);
                // The sim keeps fill-height slopes ≤ tan 34° (0.67); the visible iso surface deviates by up to ~0.15/column.
                Assert.LessOrEqual(step, 0.9f, $"slope at {x},{z} far steeper than the angle of repose (step {step:0.00})");
                if (a > 3.6f || b > 3.6f)
                {
                    sum += step;
                    n++;
                }
            }

            Assert.Less(sum / Mathf.Max(1, n), 0.6f, "the pile's flanks average below ~31°");
        }

        [Test]
        public void PileAtTheFieldEdge_SpillsOutOfTheField_InsteadOfStandingAsACliff()
        {
            Fill(2, 3, 3, 14, 10, 11, Soil); // 2×2 tower right against the edge strip (x 0..1)
            var mass = TotalMass();
            var strip = ColumnHeight(1, 10);
            Run(30f);
            Assert.AreEqual(0, _sim.ActiveCount, "pile came to rest");
            Assert.Less(TotalMass(), mass, "what slid into the edge strip left the field");
            Assert.AreEqual(strip, ColumnHeight(1, 10), 1e-4f, "the edge strip itself never fills up");
            for (var z = 9; z <= 12; z++)
            {
                var step = ColumnHeight(VoxelEditor.EdgeMargin, z) - ColumnHeight(VoxelEditor.EdgeMargin - 1, z);
                Assert.LessOrEqual(step, 0.9f, $"a cliff stands at the edge at z {z} (step {step:0.00})");
            }
        }

        [Test]
        public void Hybrid_UnsupportedSlab_LeavesTheGridAsGrains_MassAccountedFor()
        {
            Fill(6, 9, 3, 8, 6, 9, Rock);    // rock pillar
            Fill(10, 16, 7, 8, 6, 9, Soil);  // soil slab (2 voxels thick) cantilevered off the pillar
            var mass = TotalMass();
            long emitted = 0, emits = 0, falls = 0;
            _sim.ParticleBudget = 1 << 20;
            _sim.ActivateRegion(Vector3Int.zero, new Vector3Int(23, 23, 23));
            for (var t = 0f; t < 3f; t += 0.05f)
            {
                _sim.Step(t);
                foreach (var e in _sim.Emits)
                {
                    emitted += e.Units;
                    emits++;
                    falls += e.Fall;
                    Assert.AreEqual(Soil, e.Material);
                }

                Assert.AreEqual(mass, TotalMass() + emitted, "grid + grains = the same ground");
            }

            Assert.Greater(falls, 25, "the slab fell out as grains (whole cells), not by pouring cell to cell");
            Assert.GreaterOrEqual(emitted, 7 * 2 * 4 * 255 * 9 / 10, "nearly all of the slab became grains");
            for (var y = 4; y < 23; y++)
            for (var z = 2; z < 22; z++)
            for (var x = 10; x < 22; x++)
                Assert.Less(_g.Density[_g.Index(x, y, z)], VoxelGrid.Iso, $"slab cell {x},{y},{z} still hangs there");
        }

        [Test]
        public void Hybrid_ZeroBudget_IsClassicCellularSoil()
        {
            Fill(11, 12, 3, 14, 11, 12, Soil);
            var mass = TotalMass();
            _sim.ParticleBudget = 0;
            Run(5f);
            Assert.AreEqual(mass, TotalMass(), "nothing left the grid");
        }

        [Test]
        public void UnsupportedSoil_FallsDown_NothingHangsInTheAir()
        {
            Fill(6, 9, 3, 8, 6, 9, Rock);    // rock pillar
            Fill(10, 16, 8, 8, 6, 9, Soil);  // soil slab cantilevered off the pillar, 5 voxels above the floor
            Run(10f);
            for (var y = 4; y < 23; y++)
            for (var z = 2; z < 22; z++)
            for (var x = 10; x < 22; x++)
            {
                var i = _g.Index(x, y, z);
                if (_g.Density[i] < VoxelGrid.Iso) continue;
                Assert.GreaterOrEqual(_g.Density[i - _g.LayerStride], VoxelGrid.Iso, $"ground at {x},{y},{z} hangs in the air");
            }
        }

        [Test]
        public void ClayWall_HoldsUpToCohesionHeight_TallerOneSlumps()
        {
            Fill(4, 8, 3, 5, 4, 19, Clay);     // 3-voxel vertical clay face at x = 8
            Fill(14, 18, 3, 9, 4, 19, Clay);   // 7-voxel face at x = 18
            Run(15f);
            Assert.AreEqual(6f, ColumnHeight(8, 10), 0.6f, "low clay face stands");
            Assert.Greater(ColumnHeight(19, 10), 3.5f, "tall face slumped outward");
            Assert.Less(ColumnHeight(18, 10), 10f, "tall face lost height");
        }

        [Test]
        public void Rock_NeverMoves()
        {
            Fill(10, 12, 3, 10, 10, 12, Rock);
            var before = (byte[])_g.Density.Clone();
            Run(5f);
            CollectionAssert.AreEqual(before, _g.Density);
        }

        [Test]
        public void IslandFinder_FindsFloatingRock_NotAnchoredOverhang()
        {
            Fill(4, 9, 3, 9, 4, 9, Rock);      // pillar
            Fill(10, 15, 9, 9, 4, 9, Rock);    // overhang shelf attached to the pillar → anchored
            Fill(16, 18, 12, 14, 14, 16, Rock); // 27-cell block floating in the air → island
            using var finder = new IslandFinder(_g, _palette);
            Assert.AreEqual(1, finder.Find(new Vector3Int(4, 3, 4), new Vector3Int(18, 14, 16)));
            Assert.AreEqual(27, finder.Components[0].y);
            for (var k = 0; k < 27; k++)
            {
                _g.Decompose(finder.Cells[k], out var x, out var y, out var z);
                Assert.IsTrue(x >= 16 && y >= 12 && z >= 14, "only the floating block is an island");
            }

            // Loose/granular ground is not the finder's business (the soil sim drops it).
            Fill(16, 18, 12, 14, 14, 16, Soil);
            Assert.AreEqual(0, finder.Find(new Vector3Int(4, 3, 4), new Vector3Int(18, 14, 16)));
        }

        /// <summary>
        /// A column's level (the one measure the creep and ground laid at its angle use) does not jump when the soft cell under
        /// a film of loose ground fills past the iso: the film counts all the while. (It counted only from then on — the level
        /// jumped by the film, ground laid at its angle a moment before was too steep the moment after, and crept on: laid,
        /// then taken, under every heap going in on a slope.)
        /// </summary>
        [TestCase(21)]
        [TestCase(60)]
        [TestCase(100)]
        public void AColumnsLevel_DoesNotJump_WhenTheSoftCellUnderAFilmFills(int film)
        {
            _g.Density[_g.Index(5, 3, 5)] = 127;
            _g.Density[_g.Index(5, 4, 5)] = (byte)film;
            _g.Material[_g.Index(5, 3, 5)] = _g.Material[_g.Index(5, 4, 5)] = Soil;
            var before = VoxelGrid.ColumnLevel(_g.Density, _g.SizeX, _g.SizeY, _g.SizeZ, 5, 5, 3, 8);
            _g.Density[_g.Index(5, 3, 5)] = 128; // one unit more
            var after = VoxelGrid.ColumnLevel(_g.Density, _g.SizeX, _g.SizeY, _g.SizeZ, 5, 5, 3, 8);
            Assert.AreEqual(1f / 255f, after - before, 0.5f / 255f, $"a film of {film} over it: one unit more raised the level by {(after - before) * 255f:F1} units");
        }
    }
}
