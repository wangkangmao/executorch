/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

package org.pytorch.executorch.extension.llm

import android.graphics.Bitmap
import java.nio.ByteBuffer
import org.pytorch.executorch.annotations.Experimental

/**
 * An image input for a multimodal [LlmModule], bundling the pixel data with its dimensions so
 * callers do not have to pass width, height, and channels as separate arguments.
 *
 * The pixel data is raw uint8 in CHW format (all red values first, then green, then blue), held in
 * a direct [ByteBuffer] so it can be handed to [LlmModule.prefillImages] without JNI array
 * copies. Alpha is dropped: [channels] is always 3.
 */
@Experimental
class LlmImage
private constructor(
    /** Direct buffer of uint8 pixel data in CHW format, positioned at 0. */
    val data: ByteBuffer,
    val width: Int,
    val height: Int,
) {
  /** Number of color channels. Always 3 (RGB); alpha is not carried. */
  val channels: Int = CHANNELS

  companion object {
    private const val CHANNELS = 3

    /**
     * Creates an [LlmImage] from a [Bitmap], converting ARGB pixels to RGB in CHW format. The
     * bitmap is only read; it is not recycled or modified.
     *
     * @throws IllegalArgumentException if the bitmap is recycled or has non-positive dimensions
     */
    @JvmStatic
    fun fromBitmap(bitmap: Bitmap): LlmImage {
      require(!bitmap.isRecycled) { "Bitmap is recycled." }
      val width = bitmap.width
      val height = bitmap.height
      val pixels = IntArray(checkedPixelCount(width, height))
      bitmap.getPixels(pixels, 0, width, 0, 0, width, height)
      return fromArgbPixels(pixels, width, height)
    }

    /**
     * Creates an [LlmImage] from packed ARGB pixels in row-major (HWC) order, as returned by
     * [Bitmap.getPixels], converting them to RGB in CHW format. Alpha is ignored.
     *
     * @throws IllegalArgumentException if width or height is non-positive, or if [pixels] does
     *   not contain exactly width * height elements
     */
    @JvmStatic
    fun fromArgbPixels(pixels: IntArray, width: Int, height: Int): LlmImage {
      val pixelCount = checkedPixelCount(width, height)
      require(pixels.size == pixelCount) {
        "pixels size (${pixels.size}) must equal width*height ($pixelCount)."
      }
      val buffer = ByteBuffer.allocateDirect(pixelCount * CHANNELS)
      // CHW: write one channel plane at a time.
      for (shift in intArrayOf(16, 8, 0)) {
        for (pixel in pixels) {
          buffer.put(((pixel shr shift) and 0xFF).toByte())
        }
      }
      buffer.flip()
      return LlmImage(buffer, width, height)
    }

    private fun checkedPixelCount(width: Int, height: Int): Int {
      require(width > 0 && height > 0) {
        "width and height must be positive, got width=$width height=$height."
      }
      val pixelCount =
          try {
            Math.multiplyExact(width, height)
          } catch (ex: ArithmeticException) {
            throw IllegalArgumentException("width*height overflows: $width*$height.", ex)
          }
      require(pixelCount <= Int.MAX_VALUE / CHANNELS) {
        "Image is too large: width*height*channels exceeds the maximum buffer size."
      }
      return pixelCount
    }
  }
}
