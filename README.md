# GaitAnalysis-WT9011DCL-Biomedica

Sistema portátil de análisis de la marcha con 4 sensores inerciales WT9011DCL y Machine Learning.
Facultad de Ciencias, UNAM — Física Biomédica (Instrumentación Biomédica).

###Para probar la conexión de los sensores

git clone https://github.com/itzelolv/GaitAnanlysis-WT9011DCL-Biomedica.git
cd GaitAnanlysis-WT9011DCL-Biomedica

pip install -r requirements.txt

Con los sensores encendidos: 

python src/test_multi_ble.py

Muestra los nombres de los sensores y sus direcciones. Poner esas direcciones en ese mismo script test_multi_ble.py en la parte de sensores_a_probar (linea 89). Guardar esas direcciones, se ponen también en config.py. 
