
[online demo](https://huggingface.co/spaces/novakoki/mosaic)

```bash
# download dataset
curl -L -o celebrity-face-image-dataset.zip https://www.kaggle.com/api/v1/datasets/download/vishesh1412/celebrity-face-image-dataset
unzip celebrity-face-image-dataset.zip
# train textons
python train.py
# evaluate performance
python evaluate.py
# start gradio app
python app.py
