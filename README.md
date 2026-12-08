# RoseVision AI

Classification et segmentation d'échographies mammaires avec les cinq modèles retenus.

## Lancement manuel

Depuis le dossier `application`, installer une fois les dépendances :

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt -r requirements.txt
```

Puis lancer l'application :

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Adresse locale : `http://127.0.0.1:8501`.

## Code des modèles

| Modèle | Source d'entraînement | Poids utilisés |
| --- | --- | --- |
| Classifier V1, ResNet18 | `training/train_classifier.py` | `best_classifier.pt` |
| Classifier V3, époque 1, ResNet18 | `training/train_classifier_v3.py` | `classifier_epoch_01.pt` |
| Classifier V4, EfficientNet-B3 | `training/train_classifier_v4.py` | `classifier_v4_results/best_classifier_v4.pt` |
| Segmentation V8, U-Net ResNet18 | `training/train_unet_v8.py` | `last_unet_v8.pt` |
| Segmentation V9 corrigée, U-Net++ EfficientNet-B3 | `training/train_unet_v9_corrected.py` | `v9_corrected_results/best_eligible_unet_v9.pt` |

Les scripts viennent des sources originales du projet. Leurs blocs communs ont été regroupés dans `training/common.py`, `training/data.py` et `training/selection.py` ; seuls les imports ont été adaptés. V3 conserve la sauvegarde des époques et la sélection gardée. Les dépendances d'entraînement sont dans `training/requirements.txt`.

Ces scripts ne sont pas exécutés par l'application. Un réentraînement nécessite les datasets originaux et un GPU. V1, V3 et V8 demandent aussi le checkpoint historique d'initialisation `best_unet_v6.pt`, conservé dans les archives locales et exclu de cette livraison. V4 utilise `training/v4_reference_predictions.csv`. Voir les arguments avec `python training/<script>.py --help`.

Le code de prédiction est dans `application/inference.py`. Les seuils, pondérations et empreintes des cinq checkpoints sont figés dans `frozen_evaluation/frozen_config.json` : présence 25 % V1 + 75 % V3 ; malignité 25 % V1 + 75 % V4 ; segmentation 25 % V8 + 75 % V9 corrigée.

## Interface et figures

Quatre pages : accueil, analyse d'une image importée, performances enregistrées et architectures finales. Les datasets ne sont pas nécessaires pour analyser une nouvelle image. L'exactitude des pixels nécessite un masque de référence réel et aligné.

Les CSV/JSON de `frozen_test_results/`, `v4_integration_validation/` et `application/filtered_evaluation_results/` alimentent les tableaux et graphiques interactifs. Les résultats externes filtrés concernent 679 images après quatre exclusions pour alignement non vérifié, et non les 683 images du catalogue original.

Le test interne a déjà été consulté pendant le développement. Ses métriques ne constituent pas une évaluation aveugle intacte. Les scores ne sont pas des probabilités cliniques calibrées. Prototype académique.
