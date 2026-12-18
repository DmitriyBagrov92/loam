using System;
using System.Collections.Generic;
using System.IO;
using Unity.Collections;
using Unity.Mathematics;
using UnityEngine;

namespace Loam
{
    /// <summary>
    /// Ground that is alive: a grid with its soil and its grains run together, the way a host runs them. Ground that
    /// slumps or is thrown leaves the grid as grains (<see cref="GranularSolver"/>), tumbles, piles up and goes back
    /// into the grid where it comes to rest; the soil (<see cref="SoilSimulation"/>) settles what the grains left.
    /// Call <see cref="Step"/> every frame, edit with <see cref="Dig"/> and <see cref="Blast"/>, redraw the cells
    /// <see cref="Changed"/> reports, and save all of it — grid, soil, grains in flight — with <see cref="Capture"/>.
    /// <para>A game with rules of its own runs the same three parts itself; this class is the plain way to do it.</para>
    /// </summary>
    public sealed class LiveGround : IDisposable
    {
        /// <summary>Soil ticks a second.</summary>
        public const float SoilRate = 20f;

        public VoxelGrid Grid { get; }
        public GroundPalette Palette { get; }
        public SoilSimulation Soil { get; private set; }
        public GranularSolver Grains { get; }

        /// <summary>World position of the grid's zero: cell (x, y, z) is centred at Origin + (x, y, z) · cell size.</summary>
        public Vector3 Origin
        {
            get => Grains.Origin;
            set => Grains.Origin = value;
        }

        /// <summary>Cells of the grid changed (inclusive box): redraw them.</summary>
        public event Action<Vector3Int, Vector3Int> Changed;

        /// <summary>Cells the soil moved, units of ground that left the grid as grains, grains that hit the ground hard — since the counters were last cleared.</summary>
        public long MovedCells, EmittedUnits, Impacts;

        /// <summary>
        /// Density units that found no room in the grid (a column full to the top of the world). Should stay 0: ground is
        /// never lost — a nonzero count means something stacked ground where it can't stand.
        /// </summary>
        public long NoRoom { get; private set; }

        /// <summary>The ground's own clock (s): what <see cref="Step"/> has added up.</summary>
        public float Time { get; private set; }

        /// <summary>
        /// Ground the grains give back lies no steeper than its angle of repose (<see cref="VoxelEditor.DepositAtRepose"/>):
        /// what would stand steeper runs on down into the lower column beside it, as on a heap's flank. Off: straight into
        /// the cell under each grain and up.
        /// </summary>
        public bool DepositsAtRepose { get; set; }

        /// <summary>Loose ground with grains lying on it does not slide from under them: they hold it (<see cref="GranularSolver.MarkLying"/>).</summary>
        public bool GrainsHoldGround { get; set; }

        private float _soilTimer;
        private readonly List<int> _touched = new List<int>();
        private uint _random = 12345;

        public LiveGround(VoxelGrid grid, GroundPalette palette, int grains = 16384)
        {
            Grid = grid;
            Palette = palette;
            Soil = new SoilSimulation(grid, palette);
            Grains = new GranularSolver(grid, palette, grains);
        }

        /// <summary>Whether anything is moving: soil awake, or a grain not yet gone back into the ground.</summary>
        public bool Moving => Soil.ActiveCount > 0 || Grains.Count > 0;

        // ------------------------------------------------------------------ the frame

        /// <summary>One frame: the soil ticks at <see cref="SoilRate"/>, the grains every call.</summary>
        public void Step(float deltaTime)
        {
            if (!(deltaTime > 0f)) return; // (a frame of no time, as on pause: nothing moves)
            Time += deltaTime;
            _soilTimer += deltaTime;
            var tick = 1f / SoilRate;
            for (var n = 0; n < 4 && _soilTimer >= tick; n++)
            {
                _soilTimer -= tick;
                SoilTick();
            }

            if (_soilTimer > tick) _soilTimer = 0f;
            Grains.Step(Mathf.Min(deltaTime, 1f / 30f), default, false);
            GiveAll(Grains.Deposits);
            while (Grains.Impacts.TryDequeue(out _)) Impacts++;
        }

        private void SoilTick()
        {
            if (Soil.ActiveCount == 0) return;
            // What may leave the grid as grains this tick: the room the solver has left (a little is kept for crumbs).
            Soil.ParticleBudget = Mathf.Max(0, Grains.Free - 512) * GranularSolver.UnitsPerGrain;
            Soil.Step(Time, GrainsHoldGround ? Grains : null);
            var changed = Soil.Changed;
            MovedCells += changed.Length;
            var vs = Grid.VoxelSize;
            var emits = Soil.Emits;
            for (var k = 0; k < emits.Length; k++)
            {
                var e = emits[k];
                EmittedUnits += e.Units;
                Grid.Decompose(e.Cell, out var x, out var y, out var z);
                var centre = Origin + new Vector3(x, y, z) * vs;
                var rubble = (byte)(Palette.Granular[e.Material] ? 0 : 2);
                int left;
                if (e.Fall != 0)
                {
                    // A whole cell dropped: it fills the cell it was and falls from there.
                    left = Grains.EmitVolume(centre, Vector3.one * (vs * 0.45f), Vector3.down * 0.4f, 0.35f, e.Material, e.Units, 0, rubble);
                }
                else
                {
                    // The top of a cell slid off toward the lower side.
                    var share = e.Units / 255f;
                    var dir = (Vector3)e.Direction;
                    left = Grains.EmitVolume(centre + Vector3.up * (vs * (0.5f - share * 0.5f)) + dir * (vs * 0.2f),
                        new Vector3(vs * 0.4f, vs * 0.5f * share + 0.03f, vs * 0.4f), dir * 0.9f + Vector3.down * 0.2f, 0.3f, e.Material, e.Units, 0, rubble);
                }

                if (left > 0) Give(e.Cell, e.Material, left);
            }

            if (changed.Length == 0) return;
            Grains.WakeCells(changed); // grains lying on ground that moved come down with it
            Vector3Int min = new Vector3Int(int.MaxValue, int.MaxValue, int.MaxValue), max = new Vector3Int(int.MinValue, int.MinValue, int.MinValue);
            for (var k = 0; k < changed.Length; k++)
            {
                Grid.Decompose(changed[k], out var x, out var y, out var z);
                var at = new Vector3Int(x, y, z);
                min = Vector3Int.Min(min, at);
                max = Vector3Int.Max(max, at);
            }

            Changed?.Invoke(min, max);
        }

        /// <summary>
        /// A step's deposits go into the grid together (<see cref="VoxelEditor.DepositAll"/>), as <see cref="Give"/> puts
        /// each, and wake the soil where they went.
        /// </summary>
        private void GiveAll(NativeList<ParticleDeposit> deposits)
        {
            if (deposits.Length == 0) return;
            if (!_given.IsCreated)
            {
                _given = new NativeList<int>(256, Allocator.Persistent);
                _givenEnd = new NativeList<int>(256, Allocator.Persistent);
            }

            NoRoom += VoxelEditor.DepositAll(Grid, Palette, deposits.AsArray(), DepositsAtRepose, _given, _givenEnd);
            Soil.Activate(_given.AsArray());
            if (Changed == null) return;
            var from = 0;
            for (var k = 0; k < _givenEnd.Length; k++)
            {
                var to = _givenEnd[k];
                if (to == from) continue;
                Vector3Int min = new Vector3Int(int.MaxValue, int.MaxValue, int.MaxValue), max = new Vector3Int(int.MinValue, int.MinValue, int.MinValue);
                for (var t = from; t < to; t++)
                {
                    Grid.Decompose(_given[t], out var x, out var y, out var z);
                    var at = new Vector3Int(x, y, z);
                    min = Vector3Int.Min(min, at);
                    max = Vector3Int.Max(max, at);
                }

                Changed(min, max);
                from = to;
            }
        }

        private NativeList<int> _given, _givenEnd;

        /// <summary>Ground goes (back) into the grid at a cell, piling up the column where the cell is full.</summary>
        private void Give(int cell, byte material, int units)
        {
            _touched.Clear();
            NoRoom += DepositsAtRepose
                ? VoxelEditor.DepositAtRepose(Grid, Palette.Granular, Palette.Granular[material] ? Palette.ReposeTan[material] : GroundPalette.RubbleReposeTan,
                    cell, material, units, _touched)
                : VoxelEditor.Deposit(Grid, Palette.Granular, cell, material, units, _touched);
            if (_touched.Count == 0) return;
            Vector3Int min = new Vector3Int(int.MaxValue, int.MaxValue, int.MaxValue), max = new Vector3Int(int.MinValue, int.MinValue, int.MinValue);
            foreach (var i in _touched)
            {
                Soil.Activate(i);
                Grid.Decompose(i, out var x, out var y, out var z);
                var at = new Vector3Int(x, y, z);
                min = Vector3Int.Min(min, at);
                max = Vector3Int.Max(max, at);
            }

            Changed?.Invoke(min, max);
        }

        // ------------------------------------------------------------------ edits

        /// <summary>Digs a ball out of the ground at a world point with a tool that breaks ground up to <paramref name="power"/> hard. What is dug is gone (in the digger's hopper).</summary>
        public DigResult Dig(Vector3 world, float radius, int power)
        {
            var vs = Grid.VoxelSize;
            var result = VoxelEditor.DigSphere(Grid, (world - Origin) / vs, radius / vs, 255f, power, Palette.Hardness);
            Edited(result, world, radius);
            return result;
        }

        /// <summary>
        /// A blast at a world point: breaks ground up to <paramref name="hardness"/> hard within <paramref name="radius"/>
        /// and throws <paramref name="thrown"/> of it out as grains — some of it in lumps, if <see cref="GranularSolver.Clumps"/> says so.
        /// </summary>
        public DigResult Blast(Vector3 world, float radius, int hardness, float thrown = 0.85f)
        {
            var vs = Grid.VoxelSize;
            var result = VoxelEditor.Blast(Grid, (world - Origin) / vs, radius / vs, hardness, Vector3.zero, 0f, Palette.Hardness);
            Edited(result, world, radius);
            if (!result.Changed) return result;
            var units = Mathf.RoundToInt(result.Removed * Mathf.Clamp01(thrown));
            var material = Mathf.Clamp(result.DominantMaterial, 0, Palette.Hardness.Length - 1);
            var rubble = (byte)(Palette.Granular[material] ? 0 : 2);
            const int bursts = 24;
            var left = 0;
            for (var k = 0; k < bursts; k++)
            {
                // Thrown up and outwards all round, each burst its own way and speed.
                var turn = (k + Next()) / bursts * Mathf.PI * 2f;
                var tilt = Mathf.Lerp(35f, 65f, Next()) * Mathf.Deg2Rad;
                var dir = new Vector3(Mathf.Cos(turn) * Mathf.Sin(tilt), Mathf.Cos(tilt), Mathf.Sin(turn) * Mathf.Sin(tilt));
                var speed = Mathf.Sqrt(9.81f * radius * Mathf.Lerp(1.3f, 3.2f, Next()));
                left += Grains.EmitVolume(world + dir * (radius * 0.6f), Vector3.one * (radius * 0.3f), dir * speed, speed * 0.2f, material,
                    units / bursts, 0, rubble, GranularSolver.UnitsPerGrain * 2);
            }

            // What found no room among the grains lies down round the crater, spread thin over a ring of columns. (Poured
            // into a few cells of the rim, a big blast's rest stood up in columns to the top of the world, and what was
            // left over had no room at all.)
            if (left > 0) SpreadAround(world, radius, (byte)material, left);
            return result;
        }

        /// <summary>Lays <paramref name="units"/> of ground on the surface of the columns in a ring round a point, evenly.</summary>
        private void SpreadAround(Vector3 world, float radius, byte material, int units)
        {
            var vs = Grid.VoxelSize;
            var c = Grid.NearestCell(world - Origin);
            int inner = Mathf.CeilToInt(radius / vs * 1.1f), outer = Mathf.CeilToInt(radius / vs * 2.5f);
            var columns = new List<int2>();
            for (var dz = -outer; dz <= outer; dz++)
            for (var dx = -outer; dx <= outer; dx++)
            {
                var r2 = dx * dx + dz * dz;
                if (r2 < inner * inner || r2 > outer * outer) continue;
                int x = c.x + dx, z = c.z + dz;
                if (x >= 0 && z >= 0 && x < Grid.SizeX && z < Grid.SizeZ) columns.Add(new int2(x, z));
            }

            if (columns.Count == 0) return;
            for (var k = 0; k < columns.Count && units > 0; k++)
            {
                var share = units / (columns.Count - k);
                if (share <= 0) continue;
                var top = GranularSolver.DropCellIn(Grid.NativeDensity, Grid.SizeX, Grid.SizeY, Grid.SizeZ, new int3(columns[k].x, Grid.SizeY - 2, columns[k].y));
                Give(top, material, share);
                units -= share;
            }
        }

        private void Edited(DigResult result, Vector3 world, float radius)
        {
            if (!result.Changed) return;
            Soil.ActivateAround(result.Min, result.Max);
            Grains.WakeBox(world - Vector3.one * (radius + 1f), world + Vector3.one * (radius + 1f));
            Changed?.Invoke(result.Min, result.Max);
        }

        private float Next()
        {
            _random = _random * 1664525u + 1013904223u;
            return (_random >> 8) / 16777216f;
        }

        // ------------------------------------------------------------------ saving

        private const uint Magic = 0x4C4C4731; // "LLG1"

        /// <summary>
        /// The whole ground as bytes: the grid, what the soil knows (which cells are awake, which cracks are waiting),
        /// every grain where it is. Nothing is flushed or settled first: <see cref="Restore"/> goes on from this very moment.
        /// </summary>
        public byte[] Capture()
        {
            using var stream = new MemoryStream();
            using var w = new BinaryWriter(stream);
            w.Write(Magic);
            w.Write(Grid.SizeX); w.Write(Grid.SizeY); w.Write(Grid.SizeZ);
            w.Write(Time);
            w.Write(_soilTimer);
            w.Write(_random);
            w.Write(Grid.Density); w.Write(Grid.Material); w.Write(Grid.Loose); w.Write(Grid.LiquidType); w.Write(Grid.LiquidAmount);
            var soil = Soil.Capture(Time);
            w.Write(soil.Length);
            w.Write(soil);
            var grains = Grains.Capture();
            w.Write(grains.Length);
            w.Write(grains);
            w.Flush();
            return stream.ToArray();
        }

        /// <summary>
        /// Puts back what <see cref="Capture"/> took. False — and the ground is left as it was — when the bytes are not a
        /// state of a grid this size or do not fit this ground.
        /// </summary>
        public bool Restore(byte[] state)
        {
            if (state == null) return false;
            var cells = Grid.Length;
            try
            {
                using var r = new BinaryReader(new MemoryStream(state));
                if (r.ReadUInt32() != Magic) return false;
                if (r.ReadInt32() != Grid.SizeX || r.ReadInt32() != Grid.SizeY || r.ReadInt32() != Grid.SizeZ) return false;
                var time = r.ReadSingle();
                var soilTimer = r.ReadSingle();
                var random = r.ReadUInt32();
                var arrays = new byte[5][];
                for (var a = 0; a < 5; a++)
                {
                    arrays[a] = r.ReadBytes(cells);
                    if (arrays[a].Length != cells) return false;
                }

                var soilLength = r.ReadInt32();
                if (soilLength < 0 || soilLength > state.Length) return false;
                var soil = r.ReadBytes(soilLength);
                var grainsLength = r.ReadInt32();
                if (soil.Length != soilLength || grainsLength < 0 || grainsLength > state.Length) return false;
                var grains = r.ReadBytes(grainsLength);
                if (grains.Length != grainsLength) return false;

                // Checked whole before anything is touched: the grains first (they can refuse), then the rest.
                var keep = Grains.Capture();
                if (!Grains.Restore(grains)) return false;
                var fresh = new SoilSimulation(Grid, Palette) { ProtectCenter = Soil.ProtectCenter, ProtectRadius = Soil.ProtectRadius, MinEmitUnits = Soil.MinEmitUnits };
                if (!fresh.Restore(soil, time))
                {
                    fresh.Dispose();
                    Grains.Restore(keep);
                    return false;
                }

                Soil.Dispose();
                Soil = fresh;
                Buffer.BlockCopy(arrays[0], 0, Grid.Density, 0, cells);
                Buffer.BlockCopy(arrays[1], 0, Grid.Material, 0, cells);
                Buffer.BlockCopy(arrays[2], 0, Grid.Loose, 0, cells);
                Buffer.BlockCopy(arrays[3], 0, Grid.LiquidType, 0, cells);
                Buffer.BlockCopy(arrays[4], 0, Grid.LiquidAmount, 0, cells);
                Time = time;
                _soilTimer = soilTimer;
                _random = random;
                Changed?.Invoke(Vector3Int.zero, new Vector3Int(Grid.SizeX - 1, Grid.SizeY - 1, Grid.SizeZ - 1));
                return true;
            }
            catch (EndOfStreamException)
            {
                return false;
            }
        }

        public void Dispose()
        {
            Soil.Dispose();
            Grains.Dispose();
            if (_given.IsCreated) _given.Dispose();
            if (_givenEnd.IsCreated) _givenEnd.Dispose();
        }
    }
}
