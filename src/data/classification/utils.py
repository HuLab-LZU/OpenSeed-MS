from typing import List, Tuple

SIZE_PAD = 0
SIZE_TINY = 1
SIZE_SMALL = 2
SIZE_NORMAL = 3
SIZE_LARGE = 4
SIZE_XLARGE = 5
SIZE_RECT = 6
SIZE_MAP = {
    i: SIZE_TINY
    if i < 5
    else (
        SIZE_SMALL
        if i < 25  #
        else (
            SIZE_NORMAL
            if i < 100  #
            else (
                SIZE_LARGE
                if i < 400  #
                else SIZE_XLARGE
            )
        )
    )
    for i in range(2000)
}


def get_size_prompt(size: Tuple[int, int, int], n_pad=1) -> List[int]:
    """
    | code |  size range                            | description        |
    | ---- |  ----------                            | ------------       |
    |   0  |     -                                  |    unknown/pad     |
    |   1  |   [0, 5]                               |    tiny            |
    |   2  |   (5, 25]                              |    small           |
    |   3  |   (25, 100]                            |    normal          |
    |   4  |   (100, 400]                           |    large           |
    |   5  |   (400, ...]                           |    extremely large |
    |   6  |   height > 2*width or width > 2*height |    tall or wide    |
    return: (width_prompt, height_prompt, width_height_comparison)
    """
    c, h, w = size
    comp = SIZE_RECT if (w > 2 * h) or (h > 2 * w) else SIZE_PAD
    return [
        SIZE_MAP.get(h, SIZE_XLARGE),
        SIZE_MAP.get(w, SIZE_XLARGE),
        comp,
        *[SIZE_PAD for _ in range(n_pad)],
    ]
