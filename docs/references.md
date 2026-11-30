# WorldSplat-Prune — references

Working bibliography for the paper (intro + related work), organised by the
funnel in `docs/worldsplat_prune_spec.md`. arXiv IDs/venues were resolved via the
arXiv API and the arXiv search UI on 2026-11-27 unless flagged `[verify]`.

Legend: **★** = directly competing / must-cite; **★★** = closest prior art,
address explicitly; `[verify]` = needs a DOI/venue confirmation.

> **Benchmark (D25–D32).** Primary = **GauU-Scene + UAVid** (real drone oblique
> urban; pre-trained **CityGaussianV2**). The two 2026 TUM2TWIN papers remain
> related work to confront head-on: **GS4City** (arXiv:2604.11401) — LoD3 CityGML
> priors → Gaussians on TUM2TWIN; **SG-GS** (arXiv:2610.16292) — semantic-guided
> *in-training* density control for urban scenes. Your moat: *post-hoc +
> training-free* + a *real* class source + a *semantic budget*.

---

## A. 3D Gaussian Splatting — foundation

- Kerbl, Kopanas, Leimkühler, Drettakis. **3D Gaussian Splatting for Real-Time
  Radiance Field Rendering.** ACM TOG 42(4), 2023. arXiv:2308.04079.
- Barron, Mildenhall, Verbin, Srinivasan, Hedman. **Mip-NeRF 360: Unbounded
  Anti-Aliased Neural Radiance Fields.** CVPR 2022. arXiv:2111.12077.
- Turki, Ramanan, Satyanarayanan. **Mega-NeRF: Scalable Construction of Large-
  Scale NeRFs for Virtual Fly-Throughs.** CVPR 2022. arXiv:2112.10703.
- Yu, Chen, Huang, Sattler, Geiger. **Mip-Splatting: Alias-free 3D Gaussian
  Splatting.** CVPR 2024. arXiv:2311.16493.
- Lu, Yu, Xu, Xiangli, Wang, Lin, Dai. **Scaffold-GS: Structured 3D Gaussians for
  View-Adaptive Rendering.** CVPR 2024. arXiv:2312.00109.
- Kheradmand et al. **3D Gaussian Splatting as Markov Chain Monte Carlo.**
  NeurIPS 2024. arXiv:2404.09591.
- Fang, Wang. **Mini-Splatting: Representing Scenes with a Constrained Number of
  Gaussians.** ECCV 2024. arXiv:2403.14166.
- Mallick, Goel et al. **Taming 3DGS: High-Quality Radiance Fields with Limited
  Resources.** SIGGRAPH Asia 2024. arXiv:2405.14010 `[verify]` (already
  integrated in the repo).

## B. 3DGS scaled to large / urban scenes (in-training, divide-and-conquer, LoD)

- Lin et al. **VastGaussian: Vast 3D Gaussians for Large Scene Reconstruction.**
  CVPR 2024. arXiv:2402.17427.
- Liu et al. **CityGaussian: Real-time High-quality Large-Scale Scene Rendering
  with Gaussians.** ECCV 2024. arXiv:2404.01133. ★
- Liu, Luo, Mao, Peng, Zhang. **CityGaussianV2: Efficient and Geometrically
  Accurate Reconstruction for Large-Scale Scenes.** ICLR 2025. arXiv:2411.00771. ★
- Ren et al. **Octree-GS: Towards Consistent Real-time Rendering with LOD-
  Structured 3D Gaussians.** 2024. arXiv:2403.17898. ★
- Kerbl, Meuleman, Kopanas, Wimmer, Lanvin, Drettakis. **A Hierarchical 3D
  Gaussian Representation for Real-Time Rendering of Very Large Datasets
  (Hier-3DGS).** ACM TOG 43(4), 2024. arXiv:2406.12080. ★
- Wu, Qi, Shi, Zou. **BlockGaussian: Efficient Large-Scale Scene NVS via Adaptive
  Block-Based Gaussian Splatting.** CVPR 2025. arXiv:2504.09048. ★ *(tiling.)*
- Jiang et al. **Horizon-GS: Unified 3DGS for Large-Scale Aerial-to-Ground
  Scenes.** 2024. arXiv:2412.01745.
- Li et al. **HO-Gaussian: Hybrid Optimization of 3DGS for Urban Scenes.** 2024.
  arXiv:2403.20032.
- Hwang et al. **VEGS: View Extrapolation of Urban Scenes in 3DGS using Learned
  Priors.** 2024. arXiv:2407.02945.
- Yuan et al. **REUrbanGS: Robust and Efficient 3DGS for Urban Scene
  Reconstruction.** 2025. arXiv:2507.23006. ★ *(controllable LoD budget.)*
- Zhong et al. **PrismGS: Physically-Grounded Anti-Aliasing for Large-Scale
  3DGS.** 2025. arXiv:2510.07830.
- Zhang, Fan. **VAD-GS: Visibility-Aware Densification for 3DGS in Dynamic Urban
  Scenes.** 2025. arXiv:2510.09364.
- Huang, Xu, Perry. **GaussianFocus: Constrained Attention Focus for 3DGS.** 2025.
  arXiv:2503.17798.
- Deng et al. **GigaSLAM: Large-Scale Monocular SLAM with Hierarchical Gaussian
  Splats.** 2025. arXiv:2503.08071.
- Hung et al. **LoBE-GS: Load-Balanced and Efficient 3DGS for Large-Scale Scene
  Reconstruction.** WACV 2027. arXiv:2510.01767.
- Li et al. **SMW-GS: Micro-macro Gaussian Splatting with Enhanced Scalability for
  Unconstrained Scene Reconstruction.** 2025. arXiv:2506.13516.
- Li et al. **RetinaGS: Scalable Training for Dense Scene Rendering with
  Billion-Scale 3D Gaussians.** 2024. arXiv:2406.11836.
- Zhang et al. **GaRField++: Reinforced Gaussian Radiance Fields for Large-Scale
  3D Scene Reconstruction.** 2024. arXiv:2409.12774.
- Jäger, Jutzi. **EntON: Eigenentropy-Optimized Neighborhood Densification in
  3DGS.** 2026 (sub. ISPRS J). arXiv:2603.06216. ★ *(evaluates on TUM2TWIN.)*
- Vaid, Chopra, Kumar. **SharpSplat: Edge-Regularized 3DGS for High-Fidelity
  Urban Building Reconstruction from UAV Images.** IGARSS 2026. arXiv:2607.03872.

## C. Compression / pruning / compact 3DGS (the operator's lineage)

- Hanson, Tu, Singla, Jayawardhana, Zwicker, Goldstein. **PUP 3D-GS: Principled
  Uncertainty Pruning for 3D Gaussian Splatting.** CVPR 2025. arXiv:2406.10219. ★★
  *(the standard post-hoc sensitivity-pruning baseline.)*
- Fan et al. **LightGaussian: Unbounded 3D Gaussian Compression with 15x
  Reduction and 200+ FPS.** NeurIPS 2024. arXiv:2311.17245. ★
- Lee, Rho, Sun, Ko, Park. **Compact 3D Gaussian Representation for Radiance
  Field.** CVPR 2024. arXiv:2311.13681. ★
- Liu, Zhong, Zhan, Xu, Sun. **MaskGaussian: Adaptive 3D Gaussian Representation
  from Probabilistic Masks.** CVPR 2025. arXiv:2412.20522. ★
- Wang et al. **Steepest Descent Density Control for Compact 3DGS (SteepGS).**
  CVPR 2025. arXiv:2505.05587. ★
- Deng, Diao, Li, Xu. **ParetoGS: High-Quality Continuous-Budget 3DGS with Sparse
  Adapted Anchors.** 2026. arXiv:2610.34235. ★ *(continuous budget — direct.)*
- Yang et al. **GS²: Graph-based Spatial Distribution Optimization for Compact
  3DGS.** 2026. arXiv:2604.01884.
- Grubert, Barthel, Hilsmann, Eisert. **Improving Adaptive Density Control for
  3DGS.** VISAPP 2025. arXiv:2503.14274.
- Deng et al. **Improving Densification in 3DGS for High-Fidelity Rendering.**
  2025. arXiv:2508.12313.
- Li et al. **VEDAL: Variational Error-Driven Asynchronous Learning for 3DGS
  Pruning.** CGI 2026. arXiv:2606.02346.
- Guo, Xiao, Kang. **EA-3DGS: Efficient and Adaptive 3D Gaussians for Outdoor
  Scenes.** 2025. arXiv:2505.10787. *(pruning + VQ for outdoor.)*
- Zhang et al. **G²ARD-GS: Geometry-Guided Anchor-Regularized Gaussian Splatting
  Distillation.** 2026. arXiv:2608.05704. ★ *(post-hoc compression on urban/
  MatrixCity, matched budgets, vs PUP.)*
- Zhang et al. **Proxy-GS: Unified Occlusion Priors for Training and Inference in
  Structured 3DGS.** 2025. arXiv:2509.24421. *(occlusion-aware culling/LoD.)*

## D. Semantic / language / structure-aware 3DGS

- Liao, Jiang, Zhang, Hu. **SG-GS: 3DGS for Fine-grained Urban Scene
  Reconstruction via Semantic-guided Density Control and Loss Design.** 2026.
  arXiv:2610.16292. ★★ *(in-training semantic density control for urban — the
  closest C1 competitor and the "semantic density control exists" caveat.)*
- Cen et al. **SAGA: Segment Any 3D Gaussians.** AAAI 2025. arXiv:2312.00860.
- Qin, Li, Zhou, Wang, Pfister. **LangSplat: 3D Language Gaussian Splatting.**
  CVPR 2024. arXiv:2312.16084.
- Ye, Danelljan, Yu, Ke. **Gaussian Grouping: Segment and Edit Anything in 3D
  Scenes.** ECCV 2024. arXiv:2312.00732.
- Zhang, Zhu, Wysocki, Busam, Jutzi. **GS4City: Hierarchical Semantic Gaussian
  Splatting via City-Model Priors.** 2026. arXiv:2604.11401. ★★ *(LoD3 CityGML →
  Gaussians, TUM2TWIN — closest to C2.)*
- Zhang, Wysocki, Jutzi. **GS4Buildings: Prior-Guided Gaussian Splatting for 3D
  Building Reconstruction.** ISPRS 3D GeoInfo 2025. arXiv:2508.07355. ★ *(LoD2
  building models seed Gaussians; building-focused mode −71.8% primitives.)*
- Wang et al. **SemLite-GS: Semantic-Selective Parallel Gaussian Splatting for
  Lightweight Building Reconstruction from UAV Oblique Imagery.** 2026.
  arXiv:2611.19773.

## E. Urban digital twins, LoD, CityGML

- Wysocki et al. **TUM2TWIN: Introducing the Large-Scale Multimodal Urban
  Digital Twin Benchmark Dataset.** 2025 (sub. ISPRS J). arXiv:2505.07396. ★★
- Ledoux et al. **CityJSON: a compact and easy-to-use encoding of the CityGML
  data model.** Open Geospatial Data, Software and Standards 4(4), 2019.
  arXiv:1902.09155.
- **cjdb: a simple, fast, and lean database solution for the CityGML data
  model.** 2023. arXiv:2307.06621.
- **Semi-automatic conversion from OSG to CityGML (incl. LoD3/LoD4).** 2021.
  arXiv:2109.14643.
- **FoldingNet autoencoder for CityGML LoD2 building grouping.** 2022.
  arXiv:2212.13965.
- ISPRS 2025 evaluation of 3DGS for urban reconstruction. `[verify]` — cited in
  the spec §1.1; locate the exact ISPRS Archives/Journal item.

## F. ALS / LiDAR semantic segmentation (reference-geometry labels)

- Lin, Vosselman, Cao, Yang. **LGENet: Local and Global Encoder Network for
  Semantic Segmentation of ALS Point Clouds.** 2020. arXiv:2012.10192. ★
- Zhang, Yao, Zhang, Chen, Li. **HAVANA: Hard-Negative-aware SSL for ALS Point
  Cloud Semantic Segmentation.** 2022. arXiv:2210.10626.
- Wang, Yao. **A new weakly supervised approach for ALS point cloud semantic
  segmentation.** 2021. arXiv:2110.01462.

## G. 2D foundation front-ends (fallback / ablation route)

- Liu et al. **Grounding DINO: Marrying DINO with Grounded Pre-Training for
  Open-Set Object Detection.** ECCV 2024. arXiv:2303.05499.
- Ren et al. **Grounded SAM: Assembling Open-World Models for Diverse Visual
  Tasks.** 2024. arXiv:2401.14159.
- Ravi et al. **SAM 2: Segment Anything in Images and Videos.** 2024.
  arXiv:2408.00714.
- Yang et al. **Depth Anything V2.** NeurIPS 2024. arXiv:2406.09414.
- Xie, Wang, Yu, Anandkumar, Alvarez, Luo. **SegFormer: Simple and Efficient Design
  for Semantic Segmentation with Transformers.** NeurIPS 2021. arXiv:2105.15203. ★
  *(the primary class front-end, §2.2.)*

## H. Datasets & benchmarks

- Xiong, Zheng, Liu, Li. **GauU-Scene V2: Assessing the Reliability of Image-Based
  Metrics with Expansive Lidar Image Dataset Using 3DGS and NeRF.** 2024.
  arXiv:2404.04880. ★★ *(primary benchmark; real drone + LiDAR.)*
- Lyu, Vosselman, Xia, Yilmaz, Yang. **UAVid: A Semantic Segmentation Dataset for
  UAV Imagery.** ISPRS J. 2020. arXiv:1810.10438. ★★ *(primary class source;
  oblique-drone urban, 8 classes.)*
- TUM2TWIN — see E. ★★ *(fallback / context.)*
- Mip-NeRF 360 — see A. arXiv:2111.12077.
- Li et al. **MatrixCity: A Large-scale City Dataset for City-scale Neural
  Rendering and Beyond.** ICCV 2023. arXiv:2309.16553. *(deferred cross-domain arm.)*
- Lin et al. **Capturing, Reconstructing, and Simulating: the UrbanScene3D
  Dataset.** ECCV 2022. arXiv:2107.04286.
- Knapitsch et al. **Tanks and Temples.** ACM TOG 36(4), 2017. `[verify]`
- Straub et al. **The Replica Dataset: A Digital Replica of Indoor Spaces.**
  2019. arXiv:1906.05797.

---

## Priority cites for the claim (C1 + C3)

| Role | Must cite |
|---|---|
| Post-hoc pruning (baselines) | PUP 3D-GS, LightGaussian, Compact-3DGS, MaskGaussian, SteepGS |
| Budget / LoD (source asset + baselines) | **CityGaussianV2** (GauU), CityGaussian, Octree-GS, Hier-3DGS, BlockGaussian |
| Semantic density control (the caveat) | **SG-GS** (§D) |
| Reference geometry / semantics (context) | TUM2TWIN, **GS4City**, GS4Buildings, LGENet |
| Primary class front-end | **SegFormer**, **UAVid** |
| Benchmark data | **GauU-Scene**, **CityGaussianV2** |
| Urban compression | G²ARD-GS, EA-3DGS, Proxy-GS |
