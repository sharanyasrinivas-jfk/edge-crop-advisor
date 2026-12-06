/* Sanitizer check: feeds extreme integers to the fixed-point path. Build and run with
 *   cc -std=c99 -O1 -fsanitize=undefined,address -fno-sanitize-recover=all -I. ub_check.c crop_nb.c -lm
 * Exits non-zero on a wrong result; the sanitizers abort on any signed overflow / bad access. */
#include <limits.h>
#include <stdio.h>

#include "crop_nb.h"

int main(void) {
    const int32_t extremes[] = {INT32_MIN, INT32_MIN + 1, -1000000, -1, 0, 1, 1000000, INT32_MAX - 1, INT32_MAX};
    const int n = (int)(sizeof extremes / sizeof extremes[0]);
    for (int i = 0; i < n; i++) {
        for (int m = 0; m < 3; m++) { /* all inputs, 4 inputs, 1 input */
            uint8_t mask = (m == 0) ? CROP_NB_ALL_FEATURES : (m == 1) ? 0x0F : 0x01;
            int32_t xc[CROP_NB_N_FEATURES];
            int16_t xq[CROP_NB_N_FEATURES];
            for (int j = 0; j < CROP_NB_N_FEATURES; j++) xc[j] = extremes[(i + j) % n];
            crop_nb_quantize_centi(xc, xq);
            uint16_t conf = 0;
            int k = crop_nb_predict_q(xq, mask, &conf);
            if (k < 0 || k >= CROP_NB_N_CLASSES || conf == 0 || conf > 32768) {
                printf("FAIL: input %ld mask %u -> class %d conf %u\n", (long)extremes[i], mask, k, conf);
                return 1;
            }
        }
    }
    printf("ok\n");
    return 0;
}
