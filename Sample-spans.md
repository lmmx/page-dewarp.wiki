Once the spans are assembled, they are sampled to give discrete keypoints
(representative points on each span), by default at one per 20 pixels of each
text contour (`SPAN_PX_PER_STEP`) in `spans.py`:

```py
def sample_spans(shape, spans):
    span_points = []
    for span in spans:
        contour_points = []
        for cinfo in span:
            yvals = np.arange(cinfo.mask.shape[0]).reshape((-1, 1))
            totals = (yvals * cinfo.mask).sum(axis=0)
            means = np.divide(totals, cinfo.mask.sum(axis=0))
            xmin, ymin = cinfo.rect[:2]
            step = cfg.span_opts.SPAN_PX_PER_STEP
            start = np.floor_divide((np.mod((len(means) - 1), step)), 2)
            contour_points.extend([
                (x + xmin, means[x] + ymin)
                for x in range(start, len(means), step)
            ])  
        contour_points = np.array(contour_points, dtype=np.float32).reshape((-1, 1, 2))
        contour_points = pix2norm(shape, contour_points)
        span_points.append(contour_points)
    return span_points
```

This is called in the `image.py` module upon initialising `WarpedImage`,

```py
spans = self.iteratively_assemble_spans()
# Skip if no spans
if len(spans) < 1:
    print(f"skipping {self.stem} because only {len(spans)} spans")
else:
    span_points = sample_spans(self.small.shape, spans)
    n_pts = sum(map(len, span_points))
    print(f"  got {len(spans)} spans with {n_pts} points.")
```

The input is the shape of the shrunk image and the list of spans returned from
the assembly procedure as described in the previous section(s).

Note that the spans are really just `ContourInfo` classes, since the
span assembly procedure went like so:

```py
while cinfo_list:
    cinfo = cinfo_list[0]  # get the first on the list
    ...
    cur_span = []  # start a new span
    while cinfo:  # follow successors til end of span
        # remove from list (sadly making this loop *also* O(n^2)
        cinfo_list.remove(cinfo)
        cur_span.append(cinfo)  # add to span
```

> Recall: `cinfo_list` came from `WarpedImage.contour_list` which was returned
> from `WarpedImage.contour_info(text=True)` which wrapped a call to
> `Mask` and immediately returned the `Mask.contours()` method result,
> which called `get_contours` from `contours.py`... So from one end
> to the other, the `cinfo_list` is a list of the `ContourInfo` objects,
> and that's what's going in the "span": another list of `ContourInfo` objects.

Since the span is made up of `ContourInfo` objects, sampling a span
involves the mask [from step b) of the contour detection routine after dilation/erosion]

```py
yvals = np.arange(cinfo.mask.shape[0]).reshape((-1, 1))
totals = (yvals * cinfo.mask).sum(axis=0)
means = np.divide(totals, cinfo.mask.sum(axis=0))
```

`cinfo.mask.shape` is (height, width), which is also given from
`cinfo.rect` (from `cv2.boundingRect(contour)`), so the first line
creates a numpy range from 0 to the height [in pixels] of the contour
[within the current span] and then reshapes that range array
in what PyTorch calls "unsqueezing" or equivalently to calling
`np.expand_dims` on the range array with `axis=1`.

- In other words, each entry in the array becomes a singleton sub-array,
  `[1, 2, 3, ...]` becomes `[[1], [2], [3], ...]`

When this is multiplied by the mask itself, note that it's only composable
if it's a row vector (not a column vector), resulting in a row vector `totals`
with the same number of columns as the mask.

The multiplication of `yvals` (the range array indicating a row index) with
the binary `cinfo.mask` gives a mask whose entries are scaled to be the row
index, which has a side effect of turning any 1s in the top row into 0s
(and thus indistinguishable from the original 0s in the mask), but this has no
effect on the mean (as the denominator comes from the mask itself which preserves
the 1s in this top row).

Once this row vector is formed, it is divided by the column-wise sum of the
mask, i.e. it is scaled down as the mean row index of the rows of that column
that are active (i.e. 1) in the mask.

The sampling begins at a `start` point:

```py
start = np.floor_divide((np.mod((len(means) - 1), step)), 2)
```

This takes the floor of the remainder of one less than the length of the
column-wise `means` [i.e. one less than the width of the contour mask]
modulo the span sampling step size [default 20 pixels] divided by 2.

To take the first contour in the _Boston Cooking_ example image,
`len(means) - 1` is 23 (because `cinfo.mask.shape` is (9,24) i.e.
the mask has 24 columns), and the remainder of 23 mod 20 is 3,
so the floor of 3 divided by 2 is 1, which is the value of `start`.
This means that the x coordinate is +1 pixel relative to the `xmin`
(which comes from the contour's bounding box).

- The significance of the floor division by 2 is roughly to place the
  sampling points equidistant from either end of the contour, with the
  first and last points with about the same number of pixels' gap.

After this the individual tuples of the points get unsqueezed again,
from `[[1,2], [3,4], [5,6]]` to `[[[1,2]], [[3,4]], [[5,6]]]` i.e.
each point becomes the singleton entry in the only column of the row,
i.e. the array is created with the points as rows and then unsqueezed
(or reshaped) so that the row entries become nested as a single entry.

The next thing that happens is the points are normalised by the
`pix2norm` function:

```py
def pix2norm(shape, pts):
    height, width = shape[:2]
    scl = 2.0 / (max(height, width))
    offset = np.array([width, height], dtype=pts.dtype).reshape((-1, 1, 2)) * 0.5
    return (pts - offset) * scl
```

The `shape` here was `WarpedImage.small.shape` in `image.py` (upon initialisation,
as mentioned above), and the general idea of `pix2norm` is to scale the absolute
pixel values through a homothetic transformation to leave it in relative coordinates
in the range [-1,+1].

The first step is to multiply by 2 and divide by the maximum of the height or width.
The second step is to calculate an offset: the width and height as an array,
again unsqueezing it so that it has a single row of a single column with the height and width,
then halving it.

Since it was unsqueezed, when subtracted from the points, the offset is applied
along the final axis (point-wise), so half the image dimensions is subtracted
from the coordinates, making the coordinates relative to the centre of the image.

Upon returning, these relative coordinates are scaled by `scl`, becoming
expressed in relative terms (in the range `[-1,1]`) from the centre of the image
rather than absolute.
