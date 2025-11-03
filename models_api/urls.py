from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('run_alexnet/', views.run_alexnet, name='run_alexnet'),
    path('run_resunet/', views.run_resunet, name='run_resunet'),
]
