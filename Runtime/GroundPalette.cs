using UnityEngine;

namespace Loam
{
    /// <summary>One kind of ground.</summary>
    public struct GroundMaterial
    {
        public string Name;
        /// <summary>What it takes to dig or blast it (a tool breaks ground up to its own hardness); <see cref="GroundPalette.Indestructible"/> = never.</summary>
        public int Hardness;
        public Color32 Color;
        /// <summary>Soil: loose, it slides and settles to its angle of repose. Not granular: rock — it holds any shape, and broken it is rubble.</summary>
        public bool Granular;
        /// <summary>The slope (degrees) loose ground of this kind settles at.</summary>
        public float ReposeAngle;
        /// <summary>The height (cells) of a vertical face it holds before slumping.</summary>
        public int CohesionHeight;
        /// <summary>The small relief it shows where it was dug (<see cref="TerrainRefineJob"/>).</summary>
        public GroundRelief Relief;

        /// <summary>Ground nothing breaks: the bottom of a world.</summary>
        public static GroundMaterial Bedrock(Color32 color) =>
            new GroundMaterial { Name = "Bedrock", Hardness = GroundPalette.Indestructible, Color = color, ReposeAngle = 45f };
    }

    /// <summary>Per-material lookup arrays (index = the material byte of a cell). By convention the last one is bedrock.</summary>
    public sealed class GroundPalette
    {
        public const int Indestructible = 255;

        public GroundPalette(GroundMaterial[] materials)
        {
            var n = materials.Length;
            Hardness = new int[n];
            Colors = new Color32[n];
            Names = new string[n];
            Granular = new bool[n];
            ReposeTan = new float[n];
            Cohesion = new int[n];
            Reliefs = new GroundRelief[n];
            for (var i = 0; i < n; i++)
            {
                var m = materials[i];
                Hardness[i] = m.Hardness;
                Colors[i] = m.Color;
                Names[i] = m.Name;
                Granular[i] = m.Granular;
                ReposeTan[i] = m.Hardness == Indestructible ? 1f : Mathf.Tan(Mathf.Clamp(m.ReposeAngle, 5f, 85f) * Mathf.Deg2Rad);
                Cohesion[i] = m.CohesionHeight;
                Reliefs[i] = m.Relief;
            }

            BedrockIndex = n - 1;
        }

        /// <summary>Loose rock (rubble from blasts / broken boulders) settles at this slope.</summary>
        public const float RubbleReposeTan = 0.78f; // ≈ 38°

        public bool[] Granular { get; }
        /// <summary>tan(angle of repose) per material.</summary>
        public float[] ReposeTan { get; }
        /// <summary>Vertical face height (cells) the material holds before slumping.</summary>
        public int[] Cohesion { get; }
        public int[] Hardness { get; }
        public Color32[] Colors { get; }
        /// <summary>The small relief each shows where it was dug.</summary>
        public GroundRelief[] Reliefs { get; }
        public string[] Names { get; }
        public int BedrockIndex { get; }
    }
}
