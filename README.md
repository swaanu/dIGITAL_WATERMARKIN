# Neural Watermarking for Images and Video

[Open the PyTorch notebook](notebook.ipynb)

A useful watermark has two competing goals. It should leave the original image looking nearly unchanged, and it should remain recognizable after the image has been edited. This project trains an encoder and a decoder together to explore that trade-off.

## How it works

- **Embedding.** The encoder combines a 256 × 256 RGB image with a 64 × 64 grayscale watermark. Residual blocks and attention layers learn a small change to blend into the image.
- **Recovery.** The decoder takes the watermarked image and estimates the original watermark. Training balances image quality against the error in the recovered watermark.
- **Robustness.** The notebook tests recovery after JPEG compression, Gaussian noise, and cropping. The comparison plots pair each altered image with its decoded watermark.
- **Video.** Later cells apply the encoder frame by frame and average the decoded watermarks across frames to produce a single estimate.

## Explore the experiment

The saved run lists **2,000 images**, split into 1,600 training and 400 validation examples. The training cell uses AdamW, a batch size of 8, and up to 20 epochs.

To try the notebook in Colab, supply a ZIP of training images and a watermark image. Update `zip_path`, `watermark_path`, and `output_dir` in the training cell. The later examples expect `encoder_final.pth` and `decoder_final.pth` in the model directory, plus your own image or video paths.

## Interpreting the saved outputs

The notebook includes sample comparisons and incomplete runs. One image conversion receives a batched tensor, and the video examples include an undefined class and a missing checkpoint. The final metrics cell labels histogram correlation as `SSIM` and computes pixel differences on unsigned images. Recompute the metrics with floating-point images and a standard SSIM implementation before comparing models.
