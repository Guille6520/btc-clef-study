# Imagen de la Lambda del registro en vivo. Contexto de construcción: la raíz del repositorio (ver template.yaml).
# Imagen y no zip: pandas + numpy + duckdb + ccxt + scikit-learn (con scipy, que usa la línea base del informe)
# ocupan ~390 MB descomprimidos, por encima del límite de 250 MB de los paquetes zip de Lambda.
FROM public.ecr.aws/lambda/python:3.12

COPY requirements.txt /tmp/req/requirements.txt
COPY live_aws/requirements.txt /tmp/req/live.txt
RUN pip install --no-cache-dir -r /tmp/req/requirements.txt -r /tmp/req/live.txt && rm -rf /tmp/req

COPY config.toml ${LAMBDA_TASK_ROOT}/
COPY clefbt ${LAMBDA_TASK_ROOT}/clefbt
COPY live_aws/__init__.py live_aws/handler.py ${LAMBDA_TASK_ROOT}/live_aws/

CMD ["live_aws.handler.handler"]
