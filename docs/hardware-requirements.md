# Spécifications Matérielles — IDEM-ML

Ce document détaille les ressources nécessaires pour faire tourner le modèle
GLM-5.3 (inférence + fine-tuning) dans trois scénarios : local, recommandé, et
production optimale.

> **Modèle de référence :** GLM-4 9B (ou GLM-5.3 quand disponible, taille estimée
> comparable ~9-14B paramètres). Les calculs ci-dessous sont basés sur un modèle
> 9B en précision mixte et ses variantes quantifiées.

---

## 1. Développement Local (Votre MacBook Pro)

### Votre machine actuelle

| Composant | Spécification |
|-----------|---------------|
| **CPU** | Intel Core i9-9880H 8 cœurs @ 2.4 GHz |
| **RAM** | 32 GB DDR4 2667 MHz |
| **GPU** | AMD Radeon Pro 5500M (8 GB) + Intel UHD 630 |
| **Stockage** | ~500 GB SSD |

### Contraintes

- **Pas de CUDA** : les GPU AMD/Intel de ce Mac ne sont pas compatibles CUDA.
  Impossible de faire tourner vLLM, PyTorch GPU, ou LLaMA-Factory dessus.
- **Pas d'Apple Silicon** : pas de MLX ni de mémoire unifiée GPU.
- **Inférence CPU uniquement** via **Ollama** (utilise llama.cpp en arrière-plan).

### Ce qui marche et ce qui ne marche pas

| Tâche | Faisabilité | Détails |
|-------|:-----------:|---------|
| **Inférence GLM-4 9B Q4_K_M** | ✅ Oui | ~5.5 GB RAM, ~3-5 tokens/s |
| **Inférence GLM-4 9B Q8_0** | ⚠️ Limite | ~9.5 GB RAM, ~2-3 tokens/s |
| **Inférence GLM-4 9B FP16** | ❌ Non | ~18 GB RAM, trop lent en CPU |
| **Fine-tuning LoRA** | ❌ Non | Requiert GPU CUDA / Ascend |
| **Fine-tuning QLoRA 4-bit** | ❌ Non | Idem |

### Recommandations pour le dev local

- Utiliser **Ollama** avec le modèle quantifié **Q4_K_M** (meilleur ratio qualité/perf).
- La vitesse sera de **3 à 5 tokens par seconde** — suffisant pour tester les
  prompts et le flux de l'application, mais pas pour la production.
- Garder **au moins 10 GB de RAM libre** pour l'OS et les autres services Docker
  (MongoDB, Redis, etc.).

---

## 2. Serveur Recommandé (Budget modéré)

Configuration minimale pour **inférence rapide + fine-tuning LoRA**.

### Option A : GPU NVIDIA (plus mature)

| Composant | Minimum | Recommandé |
|-----------|---------|------------|
| **GPU** | 1× RTX 4090 (24 GB VRAM) | 2× RTX 4090 ou 1× A100 40 GB |
| **CPU** | 8 cœurs (AMD EPYC / Intel Xeon) | 16+ cœurs |
| **RAM** | 64 GB DDR5 | 128 GB DDR5 |
| **Stockage** | 500 GB NVMe SSD | 1 TB NVMe SSD |
| **OS** | Ubuntu 22.04 LTS | Ubuntu 22.04 LTS |
| **CUDA** | 12.1+ | 12.4+ |

**Performances attendues (1× RTX 4090) :**

| Tâche | Performance |
|-------|-------------|
| Inférence GLM 9B FP16 | ~50-80 tokens/s |
| Inférence GLM 9B INT4 | ~100-150 tokens/s |
| Fine-tuning LoRA (rank 64) | ~1-2 heures / 10k exemples |
| Fine-tuning QLoRA 4-bit | ~0.5-1 heure / 10k exemples |

### Option B : NPU Huawei Ascend (votre cible)

| Composant | Minimum | Recommandé |
|-----------|---------|------------|
| **NPU** | 1× Ascend 910B (64 GB HBM) | 2× Ascend 910B |
| **CPU** | Kunpeng 920 ou x86 compatible | 32+ cœurs |
| **RAM** | 128 GB DDR4/DDR5 | 256 GB |
| **Stockage** | 1 TB NVMe SSD | 2 TB NVMe SSD |
| **OS** | Ubuntu 22.04 / openEuler 22.03 | openEuler 22.03 (support officiel Huawei) |
| **CANN** | 8.0+ | 8.1+ (vérifier la matrice de compatibilité vLLM-Ascend) |

**Stack logiciel Ascend :**

```
Hardware:  Ascend 910B NPU
    ↓
Driver:   Ascend NPU Driver + Firmware
    ↓
CANN:     Compute Architecture for Neural Networks (SDK Huawei)
    ↓
torch-npu: Bridge PyTorch ↔ Ascend
    ↓
vLLM-Ascend: Plugin vLLM pour Ascend (PagedAttention, batching continu)
    ↓
API OpenAI-compatible (port 8000)
```

**Performances attendues (1× Ascend 910B) :**

| Tâche | Performance estimée |
|-------|---------------------|
| Inférence GLM 9B FP16 | ~40-70 tokens/s |
| Inférence GLM 9B INT8 | ~80-120 tokens/s |
| Fine-tuning LoRA (rank 64) | ~1-3 heures / 10k exemples |

---

## 3. Production Optimale (Haute disponibilité)

Configuration pour servir plusieurs utilisateurs simultanés en production.

| Composant | Spécification |
|-----------|---------------|
| **NPU/GPU** | 4× Ascend 910B (ou 4× A100 80 GB) |
| **CPU** | 64+ cœurs |
| **RAM** | 512 GB DDR5 |
| **Stockage** | 4 TB NVMe SSD (RAID 1) |
| **Réseau** | 25 Gbps+ (pour la communication inter-NPU) |
| **OS** | openEuler 22.03 LTS / Ubuntu 22.04 |

**Architecture production :**

```
                    ┌──────────────┐
                    │  Load        │
                    │  Balancer    │
                    └──────┬───────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
        ┌──────────┐ ┌──────────┐ ┌──────────┐
        │  vLLM    │ │  vLLM    │ │  vLLM    │
        │  Node 1  │ │  Node 2  │ │  Node 3  │
        │ (2× NPU) │ │ (2× NPU) │ │ (standby)│
        └──────────┘ └──────────┘ └──────────┘
```

**Performances attendues (4× Ascend 910B, batching continu) :**

| Métrique | Valeur estimée |
|----------|----------------|
| Utilisateurs concurrents | 50-100 |
| Débit total | ~200-400 tokens/s |
| Latence premier token (P50) | ~200-500 ms |
| Disponibilité cible | 99.9% |

---

## 4. Résumé comparatif

| Scénario | Coût estimé | Inférence | Fine-tuning | Utilisateurs |
|----------|:-----------:|:---------:|:-----------:|:------------:|
| **Local (votre Mac)** | 0 € | ⚠️ Lent (CPU) | ❌ Non | 1 (dev) |
| **1× RTX 4090** | ~2 000 € | ✅ Rapide | ✅ LoRA | 5-10 |
| **1× Ascend 910B** | ~5-10 000 € | ✅ Rapide | ✅ LoRA | 10-20 |
| **4× Ascend 910B** | ~20-40 000 € | ✅✅ Très rapide | ✅✅ Full FT | 50-100 |

---

## 5. Recommandation pour démarrer

### Phase 1 — Maintenant (0 €)
- **Dev local** : Ollama sur votre MacBook Pro, modèle Q4_K_M.
- **Objectif** : Valider l'intégration, tester les prompts, itérer sur la qualité.

### Phase 2 — Court terme (~2-5 000 €)
- **Serveur dédié** : 1× GPU RTX 4090 (24 GB) ou location cloud GPU.
- **Objectif** : Premiers fine-tunings LoRA, benchmarks qualité vs GLM vanilla.

### Phase 3 — Moyen terme (~10-40 000 €)
- **Serveur Ascend** : 2-4× Ascend 910B.
- **Objectif** : Production avec haute disponibilité, fine-tuning avancé, modèle
  spécialisé IDEM.

---

## 6. Fournisseurs cloud GPU (alternative au matériel propre)

Si l'achat de matériel n'est pas immédiat, ces fournisseurs proposent des GPU
à la location :

| Fournisseur | GPU disponibles | Prix indicatif/h |
|-------------|-----------------|:----------------:|
| [RunPod](https://runpod.io) | RTX 4090, A100, H100 | 0.40-3.00 $/h |
| [Lambda](https://lambdalabs.com) | A100, H100 | 1.10-2.50 $/h |
| [Vast.ai](https://vast.ai) | RTX 3090/4090 | 0.20-0.80 $/h |
| [Huawei Cloud](https://www.huaweicloud.com) | Ascend 910B | Sur devis |

> **Conseil** : Pour le fine-tuning (quelques heures), la location cloud est
> plus économique que l'achat. Pour l'inférence 24/7 en production, le matériel
> propre devient rentable à partir de ~6 mois d'utilisation continue.
