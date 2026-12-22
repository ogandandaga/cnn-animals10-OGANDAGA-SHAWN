# cnn-animals10-OGANDAGA-SHAWN
Animals-10 : CNN entraîné de zéro vs transfert d’apprentissage
Devoir de Master IA (cohorte de mars) — Shawn OGANDAGA.
1. Objectif
Comparer un CNN entraîné de zéro et un ResNet-18 préentraîné sur les dix classes d’Animals-10 : convergence, performances par classe et coût d’entraînement.
2. Environnement et versions
Google Colab avec GPU. Python 3.13, PyTorch 2.14.1, Torchvision 0.29.1, NumPy 2.4.6 (voir requirements.txt).
3. Données
    • Source : Animals-10 sur Kaggle, version 1.
    • Organisation : raw-img/<classe>/<image>, avec les dossiers cane, cavallo, elefante, farfalla, gallina, gatto, mucca, pecora, ragno, scoiattolo.
4. Téléchargement
Le notebook télécharge les données :
import kagglehub
path = kagglehub.dataset_download('alessiocorrado99/animals10/versions/1')
Si Kaggle demande une authentification, utilisez votre propre jeton, sans le versionner.
5. Protocole et graines
    • Graine 42 (Python, NumPy, PyTorch, split, DataLoader), cuDNN en mode déterministe, 2 workers initialisés par seed_worker.
    • Exclusion des images illisibles et des doublons exacts (artifacts/exclusions.csv).
    • Split stratifié 70/15/15 (artifacts/split.csv, artifacts/class_to_idx.json).
    • Images 224×224, batch 64, 10 époques au maximum, arrêt anticipé (patience 3), scheduler cosinus, weight decay 1e-4.
    • Augmentation sur le train uniquement : recadrage (0,8–1,0), retournement horizontal, ColorJitter 0,2. Normalisation ImageNet.
    • Learning rate : deux valeurs par essai, 2 époques sur 4 000 images de train et 2 000 de validation.
6. Lancer les quatre expériences
    1. Ouvrir notebook.ipynb avec un GPU.
    2. Dans la première cellule de code, régler DEBUG = False (True : essai rapide) et USE_DRIVE (True : sauvegarde sur Google Drive).
    3. Exécuter toutes les cellules dans l’ordre (Tout exécuter).
Essai	Modèle	Optimiseur
A1	CNN à 4 blocs (BatchNorm, Dropout 0,4)	SGD, momentum 0,9
A2	CNN à 4 blocs	Adam
B1	ResNet-18 IMAGENET1K_V1 (layer4 et tête entraînées)	SGD, momentum 0,9
B2	ResNet-18 IMAGENET1K_V1	Adam

Un essai déjà terminé est rechargé et non relancé. Pour repartir de zéro, supprimer results/ et checkpoints/.

7. Méthode de sélection
Le meilleur checkpoint de chaque essai est celui dont le F1 macro de validation est le plus élevé. La meilleure configuration de chaque famille est choisie avec ce même critère. Le test n’est utilisé qu’à la fin.

8. Rechargement et évaluation
La section 7 du notebook recharge les deux checkpoints retenus et les évalue sur le test. Pour recharger un modèle à la main, après avoir exécuté les sections 1 à 4 :
ckpt = torch.load(CKPT_DIR / 'B2.pt', map_location=device)  # A1, A2, B1 ou B2
model = make_model(ckpt['family'], pretrained=False)
model.load_state_dict(ckpt['state_dict'])
model.to(device).eval()
print(run_epoch(model, make_loader(eval_full, val_idx)))
Les checkpoints restent locaux : la section 6 les régénère.

9. Résultats
À générer après l’exécution.

10. Analyse
À rédiger à partir des résultats : convergence, effet de l’optimiseur, surapprentissage, classes difficiles, coût, écart validation-test.

11. Limites et pistes d’amélioration
    • Une seule graine : la variabilité n’est pas mesurée. Piste : répéter avec plusieurs graines.
    • Recherche du learning rate limitée à deux valeurs sur un sous-ensemble. Piste : grille plus large.
    • Quasi-doublons non détectés. Piste : hachage perceptuel.
    • 10 époques au maximum et fine-tuning limité à layer4. Piste : dégel progressif.

Vidéo
Lien : à ajouter
