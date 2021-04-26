The technical term for dewarping is "homography", and the matrix to describe the 'dewarping' transform
is properly known as the homography matrix

- 📖 See Szeliski (2011) _Computer Vision: Algorithms and Applications_
  ([1st ed.](https://szeliski.org/Book/1stEdition.htm))
  - §2.1: _Geometric primitives and transformations_
  - §3.6.1: _Parametric transformations_

The homography matrix uses homogeneous coordinates, indicated by a tilde over the letters.

Homogeneous coordinates are a column vector of the form [**x̃ʹ**,**ỹʹ**,**w̃ʹ**] where the **w̃ʹ**
can be considered the 'weights' that you divide by to obtain the inhomogeneous coordinates
**x̃** and **ỹ** from **x̃ʹ** and **ỹʹ**.

This is explained nicely in
[this blog post](https://mzucker.github.io/2016/10/11/unprojecting-text-with-ellipses.html) by Matt Zucker

<details><summary>Click to show Matt's nice explanation of homogeneous coordinates</summary>

<p>

![](https://raw.githubusercontent.com/lmmx/shots/master/2021/26/zucker-homogeneous-coords.png)

</p>

</summary>
