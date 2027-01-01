/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
package org.pytorch.executorch.extension.llm

import org.assertj.core.api.Assertions.assertThatThrownBy
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

/** Unit tests for [LlmImage]. */
@RunWith(JUnit4::class)
class LlmImageTest {
  @Test
  fun testFromArgbPixelsConvertsToChwRgb() {
    // 2x2 image, packed ARGB in row-major order. Alpha varies and must be dropped.
    val pixels =
        intArrayOf(
            0xFF112233.toInt(),
            0x80445566.toInt(),
            0x00778899.toInt(),
            0xFFAABBCC.toInt(),
        )
    val image = LlmImage.fromArgbPixels(pixels, width = 2, height = 2)

    assertEquals(2, image.width)
    assertEquals(2, image.height)
    assertEquals(3, image.channels)
    assertTrue(image.data.isDirect)
    assertEquals(0, image.data.position())
    assertEquals(12, image.data.remaining())

    val bytes = ByteArray(image.data.remaining())
    image.data.get(bytes)
    // CHW: red plane, then green, then blue.
    assertArrayEquals(
        byteArrayOf(0x11, 0x44, 0x77, 0xAA.toByte(), 0x22, 0x55, 0x88.toByte(), 0xBB.toByte(), 0x33, 0x66, 0x99.toByte(), 0xCC.toByte()),
        bytes,
    )
  }

  @Test
  fun testFromArgbPixelsSinglePixel() {
    val image = LlmImage.fromArgbPixels(intArrayOf(0xFF010203.toInt()), width = 1, height = 1)
    val bytes = ByteArray(image.data.remaining())
    image.data.get(bytes)
    assertArrayEquals(byteArrayOf(1, 2, 3), bytes)
  }

  @Test
  fun testFromArgbPixelsRejectsNonPositiveDimensions() {
    assertThatThrownBy { LlmImage.fromArgbPixels(intArrayOf(), width = 0, height = 1) }
        .isInstanceOf(IllegalArgumentException::class.java)
    assertThatThrownBy { LlmImage.fromArgbPixels(intArrayOf(), width = 1, height = -1) }
        .isInstanceOf(IllegalArgumentException::class.java)
  }

  @Test
  fun testFromArgbPixelsRejectsSizeMismatch() {
    assertThatThrownBy { LlmImage.fromArgbPixels(intArrayOf(0, 0, 0), width = 2, height = 2) }
        .isInstanceOf(IllegalArgumentException::class.java)
        .hasMessage("pixels size (3) must equal width*height (4).")
  }

  @Test
  fun testFromArgbPixelsRejectsOverflow() {
    assertThatThrownBy {
          LlmImage.fromArgbPixels(intArrayOf(), width = Int.MAX_VALUE, height = Int.MAX_VALUE)
        }
        .isInstanceOf(IllegalArgumentException::class.java)
  }
}
