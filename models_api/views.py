from django.http import JsonResponse
from django.shortcuts import render
from rest_framework.decorators import api_view
import os
from models_api.brain_models import cargar_datos_brain_mri, entrenar_modelo_alexnet


@api_view(['GET'])
def home(request):
    """Página principal (interfaz web)"""
    return render(request, 'index.html')


@api_view(['POST'])
def run_alexnet(request):
    """Ejecuta entrenamiento de AlexNet y ResUNet"""
    try:
        brain_df, brain_df_copy, brain_df1 = cargar_datos_brain_mri()
        results = entrenar_modelo_alexnet(brain_df1)
        plots = [f"/static/plots/{os.path.basename(p)}" for p in results["plots"]]

        return JsonResponse({
            "model": "AlexNet + ResUNet",
            "alexnet_accuracy": round(results["alexnet_accuracy"], 2),
            "resunet_accuracy": round(results["resunet_accuracy"], 2),
            "plots": plots
        })
    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)


@api_view(['POST'])
def run_resunet(request):
    """Ejecuta entrenamiento de ResUNet"""
    try:
        brain_df, brain_df_copy, brain_df1 = cargar_datos_brain_mri()
        accuracy_alex, _ = entrenar_modelo_alexnet(brain_df1)
        accuracy, plots = entrenar_modelo_resunet(None, brain_df1)
        plots = [f"/static/plots/{os.path.basename(p)}" for p in plots]
        return JsonResponse({"model": "ResUNet", "accuracy": accuracy, "plots": plots})
    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)
