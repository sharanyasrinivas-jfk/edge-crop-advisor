CC ?= gcc
CFLAGS ?= -O2 -Wall -Wextra -std=c99 -pedantic

.PHONY: demo clean
demo: demo.c crop_nb.c crop_nb.h
	$(CC) $(CFLAGS) -o crop_demo demo.c crop_nb.c -lm

clean:
	rm -f crop_demo *.o
