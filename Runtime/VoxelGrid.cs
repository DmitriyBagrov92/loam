using System;
using System.Runtime.InteropServices;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using UnityEngine;

namespace Loam
{
    /// <summary>
    /// Dense voxel volume. Each grid point stores ground density (0 = air, 255 = solid, surface at <see cref="Iso"/>),
    /// a ground material index and a liquid (type 0 = none, amount 0..255).
    /// Layout is Y-major so "below" is <c>index - LayerStride</c>.
    /// Coordinates are voxel units; world = voxel * <see cref="VoxelSize"/> (grid origin at world origin).
    /// </summary>
    public sealed class VoxelGrid : IDisposable
    {
        public const byte Iso = 128;
        public const byte FullLiquid = 255;

        /// <summary>Density change per cell across an untouched surface (what <see cref="SurfaceDensity"/> writes).</summary>
        public const float SurfaceSharpness = 64f;

        /// <summary>
        /// The density of a cell at height <paramref name="y"/> under a smooth, untouched surface at
        /// <paramref name="surface"/> (cells): how a generator fills the grid, and what <see cref="TurfCover"/> compares with.
        /// </summary>
        public static byte SurfaceDensity(float surface, int y) =>
            (byte)UnityEngine.Mathf.Clamp(UnityEngine.Mathf.RoundToInt(Iso + (surface - y) * SurfaceSharpness), 0, 255);

        public VoxelGrid(int sizeX, int sizeY, int sizeZ, float voxelSize)
        {
            SizeX = sizeX;
            SizeY = sizeY;
            SizeZ = sizeZ;
            VoxelSize = voxelSize;
            LayerStride = sizeX * sizeZ;
            var n = sizeX * sizeY * sizeZ;
            Density = new byte[n];
            Material = new byte[n];
            LiquidType = new byte[n];
            LiquidAmount = new byte[n];
            Loose = new byte[n];
            Surface = new float[sizeX * sizeZ];
        }

        public int SizeX { get; }
        public int SizeY { get; }
        public int SizeZ { get; }
        public float VoxelSize { get; }
        public int LayerStride { get; }
        public int Length => Density.Length;

        public byte[] Density { get; }
        public byte[] Material { get; }
        /// <summary>0 = none, otherwise liquid definition index + 1.</summary>
        public byte[] LiquidType { get; }
        public byte[] LiquidAmount { get; }
        /// <summary>1 = disturbed ground (dumped soil, collapse debris, rubble): granular whatever its material.</summary>
        public byte[] Loose { get; }
        /// <summary>Original (generated) surface height in voxels per column, for depth queries.</summary>
        public float[] Surface { get; }

        public int Index(int x, int y, int z) => (y * SizeZ + z) * SizeX + x;

        // ------------------------------------------------------------------ native views (Burst jobs)
        // The byte[] arrays stay the source of truth (generator, saves, tests). Jobs see the same memory through
        // NativeArrays over pinned handles — created on first use, released in Dispose.

        private GCHandle[] _pins;
        private bool _disposed;
        private NativeArray<byte> _nDensity, _nMaterial, _nLiquidType, _nLiquidAmount, _nLoose;
#if ENABLE_UNITY_COLLECTIONS_CHECKS
        private AtomicSafetyHandle[] _safety;
#endif

        public NativeArray<byte> NativeDensity { get { EnsureNative(); return _nDensity; } }
        public NativeArray<byte> NativeMaterial { get { EnsureNative(); return _nMaterial; } }
        public NativeArray<byte> NativeLiquidType { get { EnsureNative(); return _nLiquidType; } }
        public NativeArray<byte> NativeLiquidAmount { get { EnsureNative(); return _nLiquidAmount; } }
        public NativeArray<byte> NativeLoose { get { EnsureNative(); return _nLoose; } }

        private unsafe void EnsureNative()
        {
            if (_pins != null) return;
            if (_disposed) throw new ObjectDisposedException(nameof(VoxelGrid), "Native views requested after Dispose.");
            var arrays = new[] { Density, Material, LiquidType, LiquidAmount, Loose };
            _pins = new GCHandle[arrays.Length];
            var views = new NativeArray<byte>[arrays.Length];
#if ENABLE_UNITY_COLLECTIONS_CHECKS
            _safety = new AtomicSafetyHandle[arrays.Length];
#endif
            for (var i = 0; i < arrays.Length; i++)
            {
                _pins[i] = GCHandle.Alloc(arrays[i], GCHandleType.Pinned);
                views[i] = NativeArrayUnsafeUtility.ConvertExistingDataToNativeArray<byte>(
                    (void*)_pins[i].AddrOfPinnedObject(), arrays[i].Length, Allocator.None);
#if ENABLE_UNITY_COLLECTIONS_CHECKS
                _safety[i] = AtomicSafetyHandle.Create();
                NativeArrayUnsafeUtility.SetAtomicSafetyHandle(ref views[i], _safety[i]);
#endif
            }

            _nDensity = views[0];
            _nMaterial = views[1];
            _nLiquidType = views[2];
            _nLiquidAmount = views[3];
            _nLoose = views[4];
        }

        /// <summary>Releases the pinned native views (no-op if no job ever used them).</summary>
        public void Dispose()
        {
            _disposed = true;
            if (_pins == null) return;
#if ENABLE_UNITY_COLLECTIONS_CHECKS
            foreach (var h in _safety) AtomicSafetyHandle.Release(h);
            _safety = null;
#endif
            foreach (var p in _pins)
            {
                if (p.IsAllocated) p.Free();
            }

            _pins = null;
        }

        public void Decompose(int index, out int x, out int y, out int z)
        {
            y = index / LayerStride;
            var rem = index - y * LayerStride;
            z = rem / SizeX;
            x = rem - z * SizeX;
        }

        public bool InBounds(int x, int y, int z) =>
            x >= 0 && y >= 0 && z >= 0 && x < SizeX && y < SizeY && z < SizeZ;

        /// <summary>
        /// Density with edge rules: below the grid is solid, above is air, sideways clamps to the border
        /// (so the mesh simply ends at the edges instead of forming walls).
        /// </summary>
        public byte SampleDensity(int x, int y, int z)
        {
            if (y < 0) return 255;
            if (y >= SizeY) return 0;
            if (x < 0) x = 0;
            else if (x >= SizeX) x = SizeX - 1;
            if (z < 0) z = 0;
            else if (z >= SizeZ) z = SizeZ - 1;
            return Density[(y * SizeZ + z) * SizeX + x];
        }

        public bool IsSolid(int x, int y, int z) => SampleDensity(x, y, z) >= Iso;

        public float SurfaceAt(int x, int z)
        {
            x = Mathf.Clamp(x, 0, SizeX - 1);
            z = Mathf.Clamp(z, 0, SizeZ - 1);
            return Surface[z * SizeX + x];
        }

        public Vector3 WorldToVoxel(Vector3 world) => world / VoxelSize;
        public Vector3 VoxelToWorld(Vector3 voxel) => voxel * VoxelSize;

        public Vector3Int NearestCell(Vector3 world)
        {
            var v = world / VoxelSize;
            return new Vector3Int(Mathf.RoundToInt(v.x), Mathf.RoundToInt(v.y), Mathf.RoundToInt(v.z));
        }

        /// <summary>Depth (meters) of a world point below the generated surface. Negative = above ground.</summary>
        public float DepthAt(Vector3 world)
        {
            var c = NearestCell(world);
            return (SurfaceAt(c.x, c.z) * VoxelSize) - world.y;
        }
    }
}
