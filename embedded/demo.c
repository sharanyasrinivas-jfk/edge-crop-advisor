/* Host-side harness: reads CSV rows "N,P,K,temperature,humidity,ph,rainfall" from stdin
 * (an empty field = not measured) and prints, per row:
 *   class_f32,conf_f32,class_q,conf_q15,class_q_int,conf_q15_int
 * (class_q uses the float input quantiser; class_q_int the integer-only one, fed round(100*x))
 * Build:  make demo    Run:  ./crop_demo < rows.csv
 * Only used for testing and evaluation; the model itself is crop_nb.c / crop_nb.h. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "crop_nb.h"

int main(void) {
    char line[512];
    while (fgets(line, sizeof line, stdin)) {
        float x[CROP_NB_N_FEATURES] = {0};
        uint8_t mask = 0;
        char *p = line;
        for (int j = 0; j < CROP_NB_N_FEATURES; j++) {
            char *end = p;
            while (*end && *end != ',' && *end != '\n' && *end != '\r') end++;
            if (end != p) {
                x[j] = strtof(p, NULL);
                mask |= (uint8_t)(1u << j);
            }
            p = (*end == ',') ? end + 1 : end;
        }
        float conf_f;
        int cf = crop_nb_predict_f32(x, mask, &conf_f);
        int16_t xq[CROP_NB_N_FEATURES];
        uint16_t conf_q;
        crop_nb_quantize(x, xq);
        int cq = crop_nb_predict_q(xq, mask, &conf_q);
        int32_t xc[CROP_NB_N_FEATURES];
        for (int j = 0; j < CROP_NB_N_FEATURES; j++) xc[j] = (int32_t)lroundf(x[j] * 100.0f);
        int16_t xqi[CROP_NB_N_FEATURES];
        uint16_t conf_qi;
        crop_nb_quantize_centi(xc, xqi);
        int cqi = crop_nb_predict_q(xqi, mask, &conf_qi);
        printf("%d,%.6f,%d,%u,%d,%u\n", cf, conf_f, cq, (unsigned)conf_q, cqi, (unsigned)conf_qi);
    }
    return 0;
}
