The story begins with the `WarpedImage` class in the
[`image.py`](https://github.com/lmmx/page-dewarp/blob/master/src/page_dewarp/image.py) module.

- When initialised, it reads in the image file

```py
self.cv2_img = cv2.imread(imgfile)
```

- A smaller version is made (stored in the `.small` attribute) by calling `resize_to_screen()`.
