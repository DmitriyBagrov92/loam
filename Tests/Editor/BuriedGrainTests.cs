using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>
    /// A grain the ground slid over (it lay in a crater; the soil crept in over it while the grain pool was full and could
    /// not carry the slide) gives its ground back at the lowest open place close by — where it would come out if squeezed
    /// up — not on top of its own column. On top of its own column, the ground of thousands of buried clods went up one or
    /// two columns, each new cell burying the clods lying beside it: a tower up to the top of the world, and the rest of
    /// the ground with no room left in the grid.
    /// </summary>
    public class BuriedGrainTests
    {
        private const byte Soil = 0, Rock = 1;
        private const int N = 32;
        private VoxelGrid _g;
        private GroundPalette _palette;

        [SetUp]
        public void SetUp()
        {
            _palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f, CohesionHeight = 0 },
                new GroundMaterial { Name = "Rock", Hardness = 3, Color = Color.gray, ReposeAngle = 45f },
                GroundMaterial.Bedrock(Color.black),
            });
            _g = new VoxelGrid(N, N, N, 0.5f);
        }

        [TearDown]
        public void TearDown() => _g.Dispose();

        private void Column(int x, int z, int top, byte material = Soil)
        {
            for (var y = 0; y <= top; y++)
            {
                var i = _g.Index(x, y, z);
                _g.Density[i] = 255;
                _g.Material[i] = material;
            }
        }

        private void Floor(int top)
        {
            for (var z = 0; z < N; z++)
            for (var x = 0; x < N; x++)
                Column(x, z, top);
        }

        private int Drop(int x, int y, int z) => GranularSolver.DropCellIn(_g.NativeDensity, N, N, N, new int3(x, y, z));

        [Test]
        public void InTheAir_ItFallsStraightDown_AsAlways()
        {
            Floor(4);
            Assert.AreEqual(_g.Index(10, 5, 10), Drop(10, 12, 10), "onto the first ground under it");
        }

        [Test]
        public void BuriedInAColumn_ItComesOutBesideIt_WhereTheGroundIsLow([Values(10, 14, 20)] int columnTop)
        {
            // A column standing well over low ground, the grain inside it near its foot: its ground comes out at the foot,
            // next to it — not climbs to the column's top.
            Floor(4);
            Column(10, 10, columnTop);
            _g.Decompose(Drop(10, 5, 10), out var x, out var y, out var z);
            Assert.AreEqual(5, y, "at the low ground's level");
            Assert.AreEqual(1, math.max(math.abs(x - 10), math.abs(z - 10)), "in the column next to it");
        }

        [Test]
        public void UnderAThinCover_ItLiftsTheCoverOverIt([Values(5, 6, 8)] int coverTop)
        {
            // Low ground beside, but only a few cells (up to 2 m) over the grain: it lifts that (its own column), as a
            // clod buried under a thin cover, or at the bottom of a settling heap, does.
            Floor(4);
            Column(10, 10, coverTop);
            Assert.AreEqual(_g.Index(10, 5, 10), Drop(10, 5, 10), "its own cell: the deposit lifts the cover from there");
        }

        [Test]
        public void BuriedUnderAFlatField_ItComesOutAtTheSurfaceAboveIt()
        {
            // Nothing lower close by: straight up (its own cell: the deposit climbs from there to the first room).
            Floor(8);
            Assert.AreEqual(_g.Index(10, 5, 10), Drop(10, 5, 10));
        }

        [Test]
        public void BuriedUnderGroundToTheTop_ItStaysInItsColumn()
        {
            // No open cell anywhere within reach: its own column, as before (the deposit then finds no room — honestly).
            Floor(N - 1);
            Assert.AreEqual(_g.Index(10, 5, 10), Drop(10, 5, 10));
        }

        /// <summary>
        /// A blast throws more ground than the grain pool holds (as in a game's field: 8 m of air over the ground): the soil
        /// slides into the crater as cells over clods lying there, those clods go into the ground buried, and what the pool
        /// had no room for is laid round the crater. Every unit must find room in the grid, and no column stand up into the
        /// sky. (A blast's dust — the part not thrown — is gone by design: the ground's total is not compared.)
        /// </summary>
        [Test]
        public void ABlastBiggerThanTheGrainPool_LeavesEveryUnit_AndNoTower([Values(2048, 4096, 8192)] int pool)
        {
            const int sizeXZ = 48, sizeY = 40, surface = 24;
            var g = new VoxelGrid(sizeXZ, sizeY, sizeXZ, 0.5f);
            for (var y = 0; y <= surface; y++)
            for (var z = 0; z < sizeXZ; z++)
            for (var x = 0; x < sizeXZ; x++)
            {
                var i = g.Index(x, y, z);
                g.Density[i] = 255;
                g.Material[i] = y <= 2 ? Rock : Soil;
            }

            var ground = new LiveGround(g, _palette, pool);
            try
            {
                ground.Blast(new Vector3(24, surface - 1, 24) * g.VoxelSize, 3f, 2);
                for (var t = 0f; t < 120f && ground.Moving; t += 1f / 60f) ground.Step(1f / 60f);
                Assert.IsFalse(ground.Moving, "it came to rest");
                Assert.AreEqual(0, ground.NoRoom, "every unit found room in the grid");
                var highest = 0;
                for (var z = 0; z < sizeXZ; z++)
                for (var x = 0; x < sizeXZ; x++)
                for (var y = sizeY - 1; y > highest; y--)
                {
                    if (g.Density[g.Index(x, y, z)] < VoxelGrid.Iso) continue;
                    highest = y;
                    break;
                }

                Assert.LessOrEqual(highest, surface + 6, $"no tower (the highest ground at y={highest}; the field at {surface})");
            }
            finally
            {
                ground.Dispose();
                g.Dispose();
            }
        }
    }
}
