FROM hair-base:latest

RUN pip install --no-cache-dir \
    onnxruntime \
    pillow \
    numpy

COPY lambda_function.py /var/task/lambda_function.py
COPY hwk_image.jpeg /var/task/hwk_image.jpeg

CMD ["lambda_function.lambda_handler"]