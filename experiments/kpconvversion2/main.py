import os

def main():
    print("\n Lancement de KPConv optimisé\n" + "=" * 40)

    needed = ['kpconv_model.py', 'dataset.py', 'train.py']
    missing = [f for f in needed if not os.path.exists(f)]
    if missing:
        print(f" Fichiers manquants : {missing}")
        return

    if not os.path.exists("data/cubes_kpconv"):
        print("Données absentes. Génération...")
        try:
            from cube_generator import CubeGenerator
            CubeGenerator(
                points_per_face=450,
                noise_intensity=0.025,
                scale_range=(0.8, 1.2),
                density_variation=0.15,
                min_points_per_face=350
            ).generate_dataset(num_cubes=1000, output_dir="data/cubes_kpconv", seed=42)
            print("✅ Données générées.")
        except Exception as e:
            print(f" Erreur génération : {e}")
            return

    try:
        from train import train
        print(" Entraînement en cours...\n")
        metrics = train()
        if metrics:
            acc = max(metrics['val_accs']) * 100
            print(f"\nAccuracy max : {acc:.1f}%")
            if acc > 70: print("🎉 Excellent !")
            elif acc > 50: print(" Bon résultat.")
            else: print(" Résultat faible, ajustez les paramètres.")
    except Exception as e:
        print(f" Erreur entraînement : {e}")
        import traceback; traceback.print_exc()

if __name__ == "__main__":
    main()
