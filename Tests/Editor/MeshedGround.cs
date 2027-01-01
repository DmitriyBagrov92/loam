using System;
using System.Collections.Generic;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

namespace Loam.Tests
{
    /// <summary>A small piece of ground and its grains, meshed as a host does it: they lie on it, and come out of it, as it is drawn.</summary>
    internal sealed class MeshedGround : IDisposable
    {
        public const byte Soil = 0, Clay = 1, Rock = 2;
        public const int N = 32, H = 24, Chunk = 16;
        public const float Cell = 0.5f;

        public static readonly GroundPalette Palette = new GroundPalette(new[]
        {
            new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f, CohesionHeight = 1 },
            new GroundMaterial { Name = "Clay", Hardness = 2, Color = Color.red, Granular = true, ReposeAngle = 48f, CohesionHeight = 3 },
            new GroundMaterial { Name = "Rock", Hardness = 3, Color = Color.gray, ReposeAngle = 45f },
        });

        public readonly VoxelGrid Grid = new VoxelGrid(N, H, N, Cell);
        private readonly List<IDisposable> _made = new List<IDisposable>();
        private readonly List<Mesh> _meshes = new List<Mesh>();

        /// <param name="top">How high the ground stands over a column (cells).</param>
        public MeshedGround(Func<int, int, float> top)
        {
            for (var z = 0; z < N; z++)
            for (var x = 0; x < N; x++)
            {
                var h = Grid.Surface[z * N + x] = top(x, z);
                for (var y = 0; y < H; y++)
                {
                    var i = Grid.Index(x, y, z);
                    Grid.Density[i] = VoxelGrid.SurfaceDensity(h, y);
                    Grid.Material[i] = y < 2 ? Rock : Clay;
                }
            }

            Mesh();
        }

        /// <summary>Grains of this ground that stay grains: none goes back into it by itself.</summary>
        public GranularSolver Grains(ClumpSettings clumps = default)
        {
            var s = new GranularSolver(Grid, Palette, 4096) { AbsorbDelay = new Vector2(1000f, 1000f), Clumps = clumps };
            _made.Add(s);
            return s;
        }

        public void Mesh()
        {
            var origins = new List<int3>();
            for (var y = 0; y < H; y += Chunk)
            for (var z = 0; z < N; z += Chunk)
            for (var x = 0; x < N; x += Chunk)
                origins.Add(new int3(x, y, z));
            var colors = new NativeArray<Color32>(new Color32[] { Color.yellow, Color.red, Color.gray }, Allocator.TempJob);
            var at = new NativeArray<int3>(origins.ToArray(), Allocator.TempJob);
            var counts = new NativeArray<int>(origins.Count, Allocator.TempJob);
            var bounds = new NativeArray<float3x2>(origins.Count, Allocator.TempJob);
            var data = UnityEngine.Mesh.AllocateWritableMeshData(origins.Count);
            using var none = new TerrainEaseHistory(Chunk, 0);
            var slots = TerrainEaseHistory.NoneAround(origins.Count, Allocator.TempJob);
            new SurfaceNetsJob
            {
                HistoryAround = slots, HistorySlots = slots, HistoryWhich = none.Which, HistoryFrom = none.From, HistoryTo = none.To,
                HistoryFromLook = none.FromLook, HistoryToLook = none.ToLook,
                Vertex = Grid.NativeVertex, Density = Grid.NativeDensity, Material = Grid.NativeMaterial, Loose = Grid.NativeLoose, Detail = 1f, MaterialColors = colors,
                ChunkOrigins = at, SizeX = N, SizeY = H, SizeZ = N, ChunkSize = Chunk, VoxelSize = Cell, Output = data, IndexCounts = counts, Bounds = bounds,
            }.Schedule(origins.Count, 1).Complete();
            slots.Dispose();
            colors.Dispose();
            at.Dispose();
            counts.Dispose();
            bounds.Dispose();
            while (_meshes.Count < origins.Count) _meshes.Add(new Mesh());
            UnityEngine.Mesh.ApplyAndDisposeWritableMeshData(data, _meshes);
        }

        public void Dispose()
        {
            for (var i = _made.Count - 1; i >= 0; i--) _made[i].Dispose();
            foreach (var m in _meshes) UnityEngine.Object.DestroyImmediate(m);
            Grid.Dispose();
        }
    }

    /// <summary>
    /// The frames of a game: all as long, or not. Its grains are a step ahead of them (<see cref="GranularSolver.BeginStep"/>), as long as <see cref="StepReach"/>
    /// says, and are told what the frame is short of that or over it when the step is ended; what a long frame needs more by half of the longest step is done at once. Several
    /// solvers can be run side by side.
    /// </summary>
    internal sealed class Frames
    {
        private static readonly float[] Uneven = { 8.33f, 16.67f, 8.33f, 8.33f, 25f, 16.67f, 8.33f, 33.3f, 8.33f };
        private const float Longest = 1f / 30f;
        private readonly GranularSolver[] _solvers;
        private readonly float[] _ms;
        private readonly StepReach _reach = new StepReach();
        private float _clock;
        private int _n;

        public float Time { get; private set; }

        /// <summary>Where what is drawn in goes.</summary>
        public Vector3 Intake = new Vector3(8f, 7f, 3f);

        /// <param name="rate">Frames a second; 0: uneven ones, of 8 to 33 ms.</param>
        public Frames(float rate, params GranularSolver[] solvers) : this(rate > 0f ? new[] { 1000f / rate } : Uneven, solvers)
        {
        }

        /// <param name="ms">How long the frames are, one after the other, over and over (ms).</param>
        public Frames(float[] ms, params GranularSolver[] solvers)
        {
            _ms = ms;
            _solvers = solvers;
        }

        /// <summary>A frame; <paramref name="look"/> sees the grains as it draws them.</summary>
        public void Next(Action<float> look, Action<GranularSolver> deposits = null)
        {
            var dt = _ms[_n++ % _ms.Length] / 1000f;
            Time += dt;
            if (_n == 1) _clock = Time; // (the grains have come in this frame)
            var behind = Time - _clock;
            foreach (var s in _solvers)
            {
                if (s.Stepping) s.EndStep(behind);
                else s.Place(0, behind);
                deposits?.Invoke(s);
                s.Deposits.Clear();
            }

            if (behind > Longest * 0.5f)
            {
                var more = Mathf.Min(behind, Longest);
                _clock += more;
                behind -= more;
                foreach (var s in _solvers)
                {
                    s.Step(more, Intake, true);
                    deposits?.Invoke(s);
                    s.Deposits.Clear();
                }
            }

            look?.Invoke(dt);
            var step = Mathf.Min(_reach.Next(dt, -behind), Longest);
            if (step < 1e-3f) return;
            _clock += step;
            foreach (var s in _solvers) s.BeginStep(step, Intake, true);
        }
    }
}
