#!/usr/bin/env python3
"""All CPU texture copies and view creation pin the root backing across Vulkan use."""

import re
import sys
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "plugin/NVMTLObjects.m"
if len(sys.argv) > 1:
    SOURCE = Path(sys.argv.pop(1))
SRC = SOURCE.read_text()


def functions(start):
    return [m.group(0) for m in re.finditer(r"^" + start + r".*?^\}", SRC, re.M | re.S)]


class TextureBackingPinTest(unittest.TestCase):
    def assert_ordered(self, body, *steps):
        for step in steps:
            self.assertTrue(step in body, f"missing {step}")
        offsets = [body.index(step) for step in steps]
        self.assertEqual(offsets, sorted(offsets), f"expected order: {steps}")

    def test_pin_claims_root_before_waiting_for_migration(self):
        pins = functions(r"static NVMTLTexture \*nvmtl_pin_texture_backing\(")
        self.assertEqual(len(pins), 1)
        pin = pins[0]
        self.assertIn("owner = texture->_parent ?: texture", pin)
        self.assertLess(pin.index("&owner->_resRefs"), pin.index("nvmtl_res3_wait_move(&owner->_rstate)"))
        self.assertIn("cleanup(nvmtl_unpin_texture_backing)", SRC)
        self.assertIn("nvmtl_resref(*owner, -1)", functions(r"static void nvmtl_unpin_texture_backing\(")[0])

    def test_cpu_read_and_write_keep_backing_through_each_copy(self):
        for method, transfer in (
            ("getBytes", "nvmtl_vk_image_read_region_level_layer("),
            ("replaceRegion", "nvmtl_vk_image_write_region_level_layer("),
        ):
            bodies = functions(r"- \(void\)" + method + r":\(")
            self.assertEqual(len(bodies), 2)
            for overload, body in enumerate(bodies):
                with self.subTest(method=method, overload=overload):
                    self.assert_ordered(body, "NVMTL_PIN_TEXTURE_BACKING(self);", "[self mipmapLevelCount]", transfer)

    def test_view_creation_pins_parent_until_view_is_registered(self):
        constructors = functions(r"- \(id<MTLTexture>\)nvmtlViewWithFormat:\(")
        constructors += [body for body in functions(r"- \(id<MTLTexture>\)newTextureViewWithPixelFormat:\(")
                         if "nvmtl_vk_image_view_create_range(" in body]
        self.assertEqual(len(constructors), 2)
        for index, body in enumerate(constructors):
            with self.subTest(constructor=index):
                self.assert_ordered(body, "NVMTL_PIN_TEXTURE_BACKING(self);", "->_nviews",
                                    "nvmtl_vk_image_view_create_range")

    def test_backing_replacement_rechecks_eligibility_after_claim(self):
        for prefix, eligible, replacement in (
            (r"static int nvmtl_res2_move\(", "nvmtl_res2_movable(t)", "nvmtl_vk_image_migrate("),
            (r"static uint64_t nvmtl_purge_reclaim\(", "nvmtl_purge_eligible(t)", "nvmtl_vk_image_reback("),
        ):
            with self.subTest(function=prefix):
                body = functions(prefix)[0]
                claimed = body[body.index("__atomic_compare_exchange_n(&t->_rstate"):]
                self.assert_ordered(claimed, "t->_resRefs", eligible, replacement)
        page_on = [body for body in functions(r"- \(MTLPurgeableState\)setPurgeableState:\(")
                   if "nvmtl_vk_image_reback(" in body][0]
        self.assert_ordered(page_on, "&_resRefs", "!nvmtl_purge_eligible(self)", "nvmtl_vk_image_reback(")


if __name__ == "__main__":
    unittest.main()
