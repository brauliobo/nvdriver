"""Read PCI slot and device minor pairs from the nvdriver control inventory."""

import fcntl
import struct

CARD_INFO_SIZE = 72
MAX_GPUS = 32
CARD_INFO = 0xC00046C8 | ((CARD_INFO_SIZE * MAX_GPUS) << 16)


def main():
    cards = bytearray(CARD_INFO_SIZE * MAX_GPUS)
    with open("/dev/nvidia-rs-rmapi-ctl", "rb", buffering=0) as control:
        fcntl.ioctl(control, CARD_INFO, cards)

    for offset in range(0, len(cards), CARD_INFO_SIZE):
        valid, domain, bus, slot = struct.unpack_from("<B3xIBB", cards, offset)
        if valid:
            minor, = struct.unpack_from("<I", cards, offset + 56)
            print(f"{domain:04x}:{bus:02x}:{slot:02x} {minor}")


if __name__ == "__main__":
    main()
