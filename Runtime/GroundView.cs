using System.Collections.Generic;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;

namespace Loam
{
    /// <summary>
    /// Draws a <see cref="VoxelGrid"/> and gives it colliders: the grid is cut into chunks, each a mesh built by
    /// <see cref="SurfaceNetsJob"/> (smooth, with the small relief of <see cref="TerrainDetail"/>) and a MeshCollider.
    /// After editing the grid (<see cref="VoxelEditor"/>, a soil step) call <see cref="MarkDirty"/> with the cells that
    /// changed: the chunks that show them are rebuilt at the end of the frame. Put it on an object at the grid's zero
    /// corner — cell (x, y, z) is centred at its position + (x, y, z) · cell size.
    /// <para>A host with its own chunks, materials and frame order (a game) can skip this component and run the mesher
    /// itself, as this one does.</para>
    /// </summary>
    [AddComponentMenu("Loam/Ground View")]
    public sealed class GroundView : MonoBehaviour
    {
        [Tooltip("The ground's material. None: one of the package's shader Loam/Ground, which draws each material's colour.")]
        public Material Material;
        [Tooltip("Cells a side of one mesh chunk.")]
        public int ChunkSize = 16;
        [Tooltip("Give the chunks MeshColliders.")]
        public bool Colliders = true;
        [Tooltip("Scale of the small relief on the surface (0 = plain surface nets; 1 = strong, made to go under textures).")]
        public float Detail;
        [Tooltip("How fine dug ground is drawn: each face split this many times a side (1 = as it is touched, 2 or 4; TerrainRefineJob). The colliders stay plain.")]
        [Range(1, 4)] public int Fineness = 1;
        [Tooltip("How strong the relief of dug ground is (GroundMaterial.Relief; 0 = none). Only with Fineness.")]
        [Range(0f, 1f)] public float Relief = 1f;
        [Tooltip("Layer of the chunk objects.")]
        public int Layer;

        private VoxelGrid _grid;
        private NativeArray<Color32> _colours;
        private TerrainEaseHistory _history;
        private ReliefTable _reliefs;
        private bool _ownsMaterial;
        private readonly Dictionary<Vector3Int, Chunk> _chunks = new Dictionary<Vector3Int, Chunk>();
        private readonly HashSet<Vector3Int> _dirty = new HashSet<Vector3Int>();
        private readonly List<Vector3Int> _batch = new List<Vector3Int>();
        private readonly List<Mesh> _meshes = new List<Mesh>();

        private struct Chunk
        {
            public Mesh Mesh;
            /// <summary>The finer mesh that is drawn (null: the one the collider has).</summary>
            public Mesh Drawn;
            public MeshFilter Filter;
            public MeshRenderer Renderer;
            public MeshCollider Collider;
        }

        public VoxelGrid Grid => _grid;

        /// <summary>Starts drawing a grid: every chunk is built now.</summary>
        public void Show(VoxelGrid grid, GroundPalette palette)
        {
            Hide();
            _grid = grid;
            _colours = new NativeArray<Color32>(palette.Colors, Allocator.Persistent);
            if (Fineness > 1)
            {
                var reliefs = new GroundRelief[9];
                for (var i = 0; i < 8 && i < palette.Reliefs.Length; i++) reliefs[i] = palette.Reliefs[i];
                reliefs[8] = GroundRelief.Spoil;
                _reliefs = new ReliefTable(reliefs);
            }

            _history = new TerrainEaseHistory(Mathf.Max(4, ChunkSize), 1);
            if (Material == null)
            {
                Material = new Material(Resources.Load<Shader>("LoamGround")) { name = "Loam Ground", hideFlags = HideFlags.DontSave };
                _ownsMaterial = true;
            }

            // The package's shader colours the ground by its materials (the first eight).
            var colours = new Color[8];
            for (var i = 0; i < 8; i++) colours[i] = i < palette.Colors.Length ? (Color)palette.Colors[i] : Color.gray;
            Material.SetColorArray("_LoamColours", colours);
            MarkDirty(Vector3Int.zero, new Vector3Int(grid.SizeX - 1, grid.SizeY - 1, grid.SizeZ - 1));
            Flush();
        }

        /// <summary>Stops drawing (the grid itself is left alone).</summary>
        public void Hide()
        {
            _grid = null;
            foreach (var chunk in _chunks.Values)
            {
                if (chunk.Renderer != null) Kill(chunk.Renderer.gameObject);
                Kill(chunk.Mesh);
                Kill(chunk.Drawn);
            }

            _chunks.Clear();
            _dirty.Clear();
            if (_colours.IsCreated) _colours.Dispose();
            _history?.Dispose();
            _history = null;
            _reliefs?.Dispose();
            _reliefs = null;
            if (_ownsMaterial && Material != null)
            {
                Kill(Material);
                Material = null;
                _ownsMaterial = false;
            }
        }

        private void OnDestroy() => Hide();

        /// <summary>The cells in this box (inclusive) changed: the chunks that show them are rebuilt at the end of the frame.</summary>
        public void MarkDirty(Vector3Int min, Vector3Int max)
        {
            if (_grid == null) return;
            var size = Mathf.Max(4, ChunkSize);
            // A cell's change moves the smoothed surface a few cells round it, and chunks share their border vertices.
            const int reach = SurfaceRelax.Iterations + 2;
            var lo = Vector3Int.Max(min - Vector3Int.one * reach, Vector3Int.zero);
            var hi = Vector3Int.Min(max + Vector3Int.one * reach, new Vector3Int(_grid.SizeX - 1, _grid.SizeY - 1, _grid.SizeZ - 1));
            for (var cy = lo.y / size; cy <= hi.y / size; cy++)
            for (var cz = lo.z / size; cz <= hi.z / size; cz++)
            for (var cx = lo.x / size; cx <= hi.x / size; cx++)
                _dirty.Add(new Vector3Int(cx, cy, cz));
        }

        /// <summary>One cell changed (as a soil step reports them).</summary>
        public void MarkDirty(int cell)
        {
            _grid.Decompose(cell, out var x, out var y, out var z);
            var at = new Vector3Int(x, y, z);
            MarkDirty(at, at);
        }

        private void LateUpdate() => Flush();

        /// <summary>Rebuilds every dirty chunk now.</summary>
        public void Flush()
        {
            if (_grid == null || _dirty.Count == 0) return;
            _batch.Clear();
            _batch.AddRange(_dirty);
            _dirty.Clear();
            var n = _batch.Count;
            var size = Mathf.Max(4, ChunkSize);
            var origins = new NativeArray<int3>(n, Allocator.TempJob);
            var counts = new NativeArray<int>(n, Allocator.TempJob);
            var bounds = new NativeArray<float3x2>(n, Allocator.TempJob);
            // (No easing here: nothing is remembered of what was drawn, every vertex is drawn where it is.)
            var slots = new NativeArray<int>(n, Allocator.TempJob);
            var around = new NativeArray<int>(n * TerrainEaseHistory.Around, Allocator.TempJob);
            for (var i = 0; i < n; i++)
            {
                origins[i] = new int3(_batch[i].x, _batch[i].y, _batch[i].z) * size;
                slots[i] = -1;
            }

            for (var i = 0; i < around.Length; i++) around[i] = -1;
            var data = Mesh.AllocateWritableMeshData(n);
            new SurfaceNetsJob
            {
                HistoryAround = around, HistorySlots = slots, HistoryWhich = _history.Which, HistoryFrom = _history.From, HistoryTo = _history.To,
                HistoryFromLook = _history.FromLook, HistoryToLook = _history.ToLook, Now = 0f, Vertex = _grid.NativeVertex,
                Density = _grid.NativeDensity, Material = _grid.NativeMaterial, Loose = _grid.NativeLoose, Detail = Detail,
                MaterialColors = _colours, ChunkOrigins = origins,
                SizeX = _grid.SizeX, SizeY = _grid.SizeY, SizeZ = _grid.SizeZ, ChunkSize = size, VoxelSize = _grid.VoxelSize,
                Output = data, IndexCounts = counts, Bounds = bounds,
            }.Schedule(n, 1).Complete();

            _meshes.Clear();
            for (var i = 0; i < n; i++) _meshes.Add(ChunkAt(_batch[i], size).Mesh);
            Mesh.ApplyAndDisposeWritableMeshData(data, _meshes, MeshUpdateFlags.DontValidateIndices | MeshUpdateFlags.DontRecalculateBounds);
            for (var i = 0; i < n; i++)
            {
                var b = bounds[i];
                _meshes[i].bounds = new Bounds((b.c0 + b.c1) * 0.5f, b.c1 - b.c0);
                var chunk = _chunks[_batch[i]];
                var any = counts[i] > 0;
                chunk.Renderer.enabled = any;
                if (chunk.Collider == null) continue;
                // (Assigning the mesh again makes the collider take its new shape.)
                chunk.Collider.sharedMesh = null;
                chunk.Collider.enabled = any;
                if (any) chunk.Collider.sharedMesh = _meshes[i];
            }

            if (_reliefs != null) Refine(origins, size);
            origins.Dispose();
            counts.Dispose();
            bounds.Dispose();
            slots.Dispose();
            around.Dispose();
        }

        /// <summary>Draws the chunks just built finer where they were dug.</summary>
        private void Refine(NativeArray<int3> origins, int size)
        {
            var g = _grid;
            var n = origins.Length;
            var count = new int3((g.SizeX + size - 1) / size, (g.SizeY + size - 1) / size, (g.SizeZ + size - 1) / size);
            var levels = new NativeArray<byte>(count.x * count.y * count.z, Allocator.TempJob);
            for (var i = 0; i < levels.Length; i++) levels[i] = (byte)(Fineness >= 4 ? 4 : 2);
            var intact = new NativeArray<byte>(g.SizeX * g.SizeZ, Allocator.TempJob);
            for (var z = 0; z < g.SizeZ; z++)
            for (var x = 0; x < g.SizeX; x++) intact[z * g.SizeX + x] = (byte)(TurfCover.Intact(g, x, z) > 127 ? 1 : 0);
            var surface = new NativeArray<float>(g.Surface, Allocator.TempJob);
            var bounds = new NativeArray<float3x2>(n, Allocator.TempJob);
            var dug = new NativeArray<byte>(n, Allocator.TempJob);
            var whole = new NativeArray<int>(n, Allocator.TempJob);
            // (No easing here either: nothing is known of what was drawn.)
            var around = TerrainEaseHistory.NoneAround(n, Allocator.TempJob);
            var data = Mesh.AllocateWritableMeshData(n);
            using (var input = Mesh.AcquireReadOnlyMeshData(_meshes))
            {
                new TerrainRefineJob
                {
                    Input = input, Output = data, ChunkOrigins = origins, Vertex = g.NativeVertex, Intact = intact, Surface = surface, Levels = levels,
                    Reliefs = _reliefs, SizeX = g.SizeX, SizeY = g.SizeY, SizeZ = g.SizeZ, ChunkSize = size, ChunksX = count.x, ChunksY = count.y,
                    ChunksZ = count.z, VoxelSize = g.VoxelSize, Relief = Relief, Bounds = bounds, Dug = dug, Whole = whole,
                    Density = g.NativeDensity, Material = g.NativeMaterial, Loose = g.NativeLoose, Drawn = input, DrawnAround = around, Now = 0f,
                }.Schedule(n, 1).Complete();
            }

            _meshes.Clear();
            for (var i = 0; i < n; i++)
            {
                var chunk = _chunks[_batch[i]];
                if (chunk.Drawn == null)
                {
                    chunk.Drawn = new Mesh { name = chunk.Mesh.name + " (drawn)", hideFlags = HideFlags.DontSave };
                    chunk.Drawn.MarkDynamic();
                    chunk.Filter.sharedMesh = chunk.Drawn;
                    _chunks[_batch[i]] = chunk;
                }

                _meshes.Add(chunk.Drawn);
            }

            Mesh.ApplyAndDisposeWritableMeshData(data, _meshes, MeshUpdateFlags.DontValidateIndices | MeshUpdateFlags.DontRecalculateBounds);
            for (var i = 0; i < n; i++) _meshes[i].bounds = new Bounds((bounds[i].c0 + bounds[i].c1) * 0.5f, bounds[i].c1 - bounds[i].c0);
            levels.Dispose();
            intact.Dispose();
            surface.Dispose();
            bounds.Dispose();
            dug.Dispose();
            whole.Dispose();
            around.Dispose();
        }

        private Chunk ChunkAt(Vector3Int key, int size)
        {
            if (_chunks.TryGetValue(key, out var chunk)) return chunk;
            var go = new GameObject($"Ground {key.x} {key.y} {key.z}") { hideFlags = HideFlags.DontSave, layer = Layer };
            go.transform.SetParent(transform, false);
            go.transform.localPosition = (Vector3)(key * size) * _grid.VoxelSize;
            var mesh = new Mesh { name = go.name, hideFlags = HideFlags.DontSave };
            mesh.MarkDynamic();
            var filter = go.AddComponent<MeshFilter>();
            filter.sharedMesh = mesh;
            var renderer = go.AddComponent<MeshRenderer>();
            renderer.sharedMaterial = Material;
            renderer.enabled = false;
            chunk = new Chunk { Mesh = mesh, Filter = filter, Renderer = renderer, Collider = Colliders ? go.AddComponent<MeshCollider>() : null };
            _chunks[key] = chunk;
            return chunk;
        }

        private static void Kill(Object o)
        {
            if (o == null) return;
            if (Application.isPlaying) Destroy(o);
            else DestroyImmediate(o);
        }
    }
}
