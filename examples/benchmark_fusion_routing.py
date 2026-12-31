# *****************************************************************************
# Copyright (c) 2025 AISS Group at Harbin Institute of Technology. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# *****************************************************************************

"""Checked NumPilot-scientific migrations and original array drivers for realworld-v2."""

import argparse
import ast
import hashlib
import json
import linecache
from pathlib import Path
from zipfile import ZipFile

import benchmark_scientific_fusion as sci
import numpy as np

# Source and NumPilot output digests, reviewed together before execution.
REVIEWED = {
    "R0174": (
        "edc65f6379a5b834b54be39fbba7beb0c7962aeb9cddf9937df5c759ac9e5d34",
        "fbd76ebe4af6fb6a7d7a352c36b706d15b7bf6316ecf3133e6ab5792e2253f92",
    ),
    "R0221": (
        "cf7205c2940433395f49a165aca5f6ae01a7bfb725532aea9685d23f34dddebf",
        "2f3828b06e0a00d9f8b6d24b61bddb161d81a301c16f4cc979d4a65e1a105497",
    ),
    "R0251": (
        "ab08b589e41ad00da2ea5a26601604f556b31c77c85064ce6db96de27660ee9a",
        "d31e95cba54957424673494c17e02297cb99138908e485e3bc800b34cef4cc38",
    ),
    "R0271": (
        "0ed06e949eea0e29e333622a243cc215ee104fe8a346717eaed8c9ee4f25c7e2",
        "b45896cdec8d5630652eeca745af41ba42e5aa5281f577e560dd1861b429bb68",
    ),
    "R0384": (
        "ceac66c214a86213da2e9206c12bcea44a16fd757cbf47207de21c8f3ddeb7cb",
        "003d5a0e3bd39594a71cc961bdec151d56a22935fd6b0bc05831bfb20ccf4f86",
    ),
    "R0407": (
        "bd0923461ee691fb1e635af1ca144c5ce11975ca802a51a9ed4880b5779f5d2a",
        "406a2a9b9d6aef76f3dcdc8faee975ad8bf1bd7695abbb07b58505f4b0e87006",
    ),
    "R0463": (
        "fe0f0c141b3e14c660a7f1c0a81551c4e7bc2107ff7df134e93188e4fb37e8ea",
        "0b349e8e8bcc72f3b1d80ac285d1f5608ba6b67a50d6d02eb2d4b388bedd5890",
    ),
    # Fallback controls use operations outside the vector program.
    "R0210": (
        "deec05ed6d8b82c52384b82e23517232ef5c5d78cdb711a8d848659f57ccee29",
        "b1f5695fa3086df52798238bb4c56b2605aca2edd60bb308e40bd4c89523d638",
    ),
    "R0454": (
        "b4c0acbdb9bf24a4144703b37995c215acd479fea4fd98b6a7e54955a2a56e05",
        "2c28f599d9b5d58a6fb95aa2059439242dc4dda7d9c4ba6915ac7a36194164b9",
    ),
    "R0457": (
        "2551d7c35fceaced240ce8466424e6c7439f26f9832f7259b831b0dea3d37b9a",
        "020bf88a04180e9b3a7693708b859e51796e53b054d9907076a69e4830dacc70",
    ),
    "R0480": (
        "aa5f33c5e9388906c87bad7a9d27b39595f39bd1595c0fff402a295552c8c7de",
        "f6fae6e88bcf70fdba1af3014ba4a94ae56d23cf3100aff6d66b5c206409d7a1",
    ),
    "R0497": (
        "15667a0cc948500011b55cf1b8a59b591bfd328ebb58ad6c08dd24672117d2fc",
        "3c14049d25aa6005730125556796498e122216fa66ace4c5a4c0739490924938",
    ),
    # Rank variants of signal power, Gaussian, exponential and normalization.
    "R0272": (
        "4a5522ccf631298a7de24c19ec9e8616f8ffe1cc4dc3ce9d67e9af6a713fe5a7",
        "d36d4cac02432105ab9e8139d35887c2b113ecba08a7cad734d804b9b7319396",
    ),
    "R0453": (
        "c7b6b6451048815afa4c13f680f5d5f26e8407578b885474f655d7d34888c2c5",
        "759575cafd90a673889a1b4025e4ffa1fc1854292b8a52b5be065c10cb63f431",
    ),
    "R0485": (
        "6ee92344cbe7d8cdeaa4b194f274ff06e05dd63a9f0a8279c2f4495b40ef6588",
        "fe5737fdbd17607f8c5c39f0e5ea7f9dd8694b77905f355f8705a28fc42c114a",
    ),
    "R0561": (
        "7633a45994c8ad899c73b1ce535eeb70d7066549a1d17167ed9a776b015b076a",
        "eabd34e49818ef22c4f93d7461a932681b5f7c738ecd5ee5a9082f6000f15694",
    ),
    # Scalar MAE and two-axis reductions with keepdims in the migration.
    "R0320": (
        "705fcb7d84c92615b6407c02847b9f006d45bc627f59fcabfc5a83238aa9dd60",
        "cd5d87940c2283300ea3f2ec3d3ff4f08e447436d926fc01222bd74755117687",
    ),
    "R0321": (
        "618816a4cae7e94e3f066a2f5a83ace57d9c69443a129e33cc80d776794dd1c6",
        "0b69f1fecef6fc86a003f968fa21bb6525c0eb1b32e6985a0fb2e04ca5d84ca8",
    ),
    "R0408": (
        "a69d3da9dbd767216264f7893e48db5290d131d4823e37191bbd58cac8eaeb76",
        "d96f32f6f47f89214d33400fb310f7b0f503b83789c439210427288ee3971357",
    ),
    "R0460": (
        "39f4eb5a206697e7ab51e7483b00b48600b4a4bf27d234cfb62aea5063e99f81",
        "7fc2b286079ab4d99d9c0e3b7f02bdf6e43835023526291ee57516da6a56901d",
    ),
    "R0464": (
        "750696515565b6235c778fa176fb36fed3878754e7eb2d38f568893b47bac913",
        "fe5b036dd3212074312fbd3220daa9ab8c5ed6040af7064c3d2380c0bbfe9fa1",
    ),
    "R0468": (
        "5c3328f81aa2ecdb34b8bc8d0d74de398d977606602afaa08d39b8aa84a0c4db",
        "7aa2922eceb986ebd2e1b21d87276d34eff35f336fa157ff6ba99b842e27afd5",
    ),
    # Independent controls for unsupported sum, log, sin and max graphs.
    "R0013": (
        "8847fdcfe4beddeea0e81412dda27e801fd86fa1355c674485e9efe73a006091",
        "1da1f12af77fbbc5134108fb002a6bb5d9a851696cd4a937b39030c2914510c3",
    ),
    "R0209": (
        "932fa55a36e9d0b471ee931f4f8587d419ebc046326855088cc4e658c1187a03",
        "c5dbebb13581ecd0138af5abbcdbf0a2b2a9129c3432fcafe99dfe09934c521b",
    ),
    "R0259": (
        "952a82ef9e648ff25b5e7adbceaec3ebeb3df5c36e0f42d610c57e2b875a56b3",
        "308ad3ebd324acf04f80732db5402271a7df51ab858e34f78d7dfb9b0cbe8e53",
    ),
    "R0458": (
        "8c211a1546adafdb74fb1c8079d95b2b4971170b8ffc3e531c8cce994f5fca0a",
        "98ee4849f87f65f97123f50a3135b0696e0053dd0c01eb69a9adceb482100aba",
    ),
    "R0476": (
        "48adac2229b59ad9ce418a495981b98b6fd74ced82a477684a128d540a60d8a8",
        "425cebd4707f370dd35ab706b19dcd43f99c1976d33dbc9a80a55197f2f8f425",
    ),
    "R0471": (
        "477be66688d7ac4e5ffb1e868a6b588a07b31311a2b2eb731320bee733cb47e8",
        "dc916b3d1d22ac22f3b7e9b64c80f619d83c91e82a31da9343f7082ba2bfc07c",
    ),
    "R0492": (
        "52dc50cf56314c1c7c5df8d6d9a1252ab50e780cd6cd3d73c4a19cd2b05e2cd9",
        "d669be62dce547e784fc2f59e13b8d79ce4d8f6fece6cbe56cc60de842708515",
    ),
    "R0188": (
        "a6074e49d90663801540bc669c85f50680ad169ed4d2784ea99f737e7488dbb6",
        "6ec25305774228c9efb767a1a72395ba35e36d7ec9428b157453b60888cff6e9",
    ),
    # Tall-matrix controls for clipping, nonlinear maps and maximum reductions.
    "R0012": (
        "3efa329de1b4d23edf2f8633748ee8e69fdbb0419bd892b69557ef481fd2368f",
        "14ec402155247e5ad933d4db4fd01a152cb5c1801b2c2a3a35a19e0254590b5b",
    ),
    "R0016": (
        "4122777037dd26fb8ceeaf79478a511e5768c3621b76d0b67888cbe1d6d490b5",
        "e51d294958d81fc43484d7fd1df6e31bd80ac5ff40fc3d0636021d058c8c6add",
    ),
    "R0020": (
        "54889ddf0477e1290207438e7c5854f2cdb941168d4dd2ec6fe2e78d8b346c19",
        "a9a46770e62c5ed6a79a6b5ec3bad0cec6ed2b764797623eb68795ae8045f8c0",
    ),
    "R0260": (
        "481606259527580d5b706a95067189a7816609aaa580045491ac853698478e45",
        "8fa14bc6130c230f005bf6115d5214a419bd5b9408f298ca415211a692f66f5d",
    ),
    "R0266": (
        "9b7a2bff7bfdfe30890113d77decafd6e70c8bd77573b0d9173185f910f239a6",
        "de575d03fc34cbdaf7d4fa4f73f002f3c0d1a86ad323072bfb580b8524d3a891",
    ),
    "R0436": (
        "9a3ea0a2eb17aaf4c551fa7350fbe9ed0d2de85b490c4731368f777f78a8a761",
        "af91d9b0b5139d6fc90047292931b57a08f62a3b730e4341ca85fc12f35eb44e",
    ),
    "R0477": (
        "2d123d1acab0333f429459a8bf2c6faef747348e2c0428056206f104d29e84dd",
        "8f28aabc50c1c1080139158ecb9e8320a3904811bf9ec8783be5fae360afbfc8",
    ),
    "R0481": (
        "96e2b4c555a6ceb4c8002ee4ec4496fd590ffb28091e19a25b33a690d183ce75",
        "f35cc82a509c94dea624fa910f5da43753a8641a8836778140d7356dba390bae",
    ),
    # Euclidean distance, L2 and max reductions guard against false matches.
    "R0125": (
        "54e6da0419db39130dce88635a227e9dc32099f275a27838de54ffc76bcb9107",
        "cb1fbce859af800a9c5bd18a4e6d5f727fbe482cbfcdec9f74af4422fd655aa4",
    ),
    "R0126": (
        "de8b2f8fb6f7f1ab7b821d25b4fcb3899158bba4ff5f8ec59822a6f3e88c15fa",
        "443dbcb7d0d3f0ab7e0a470971dc2db550b6159d5e018b5b2bb08508fd251672",
    ),
    "R0499": (
        "361abe7a9c7505f874541376425df7312f66f11b11ad29de4dd87be8240bc0aa",
        "f78cbe652c78377cf581e11d50dcba522f2437f481d5f83b39729bc7c9de02da",
    ),
    "R0478": (
        "ba44ad8c9f142430fdd21daa4c9381efdf0f5e4bf063e7835bc5f862abdee910",
        "a82b0887de61d45f7c6d2715bf8daf35662aff05366679b4548400ef9e7fb3c1",
    ),
    "R0479": (
        "5d4227e9f27df088c62e6c7e7f8a8890401ae0feb9308e59427ecfe79b64f1a2",
        "0691222c8205c409a59b7d1f3acd49226136c6e8607cbcc95ed971c4e5794e6f",
    ),
    "R0482": (
        "e5adb5bd5a936787d18208f99f41865d1f289f0b92d3cbf4370083375a8ea742",
        "425cebd4707f370dd35ab706b19dcd43f99c1976d33dbc9a80a55197f2f8f425",
    ),
    "R0483": (
        "ef551f0ec47847fbf62cbd6fe9d14e38ca0b23bdade5e87077637b48ca923ca0",
        "8f28aabc50c1c1080139158ecb9e8320a3904811bf9ec8783be5fae360afbfc8",
    ),
    "R0435": (
        "5fec770e1dfedc43233c69a24b406dec99378640f9198c4edd2a5e293d97b433",
        "be155f05a1f53c9f878778ae85ab195463b6cc489b0096a81a1d36b7552619fb",
    ),
    # Negative controls for clamps, non-mean reductions and rounding.
    "R0011": (
        "113044aaecd40a40f3baa950c78983b2b3a88e2fdffe982eaf6d0d673342dc45",
        "83cadf45bb78ece8708e11b47da030b4ae44519e8c34cdec0873e281cf02b25c",
    ),
    "R0015": (
        "bd598761ebea94cadae0ea71d3491c5688a62d33dec2d606437e1a4b32453b12",
        "ea1d89037e7cf51334d1179d5425b9ff43dbe2c1c71dd30f12dbf2620e3ed5c3",
    ),
    "R0019": (
        "b89b18150227c34bc68aebd0b14158a0d4259da9282901f4d9ba67f07e7c1d66",
        "e2b874557bd7f17db049d4b90cfc8e643ad0daa6dbe59970aae5a8dc4eb2ca8a",
    ),
    "R0021": (
        "a19d8e213f4458be585676b0a99df87444e70db88e7296df845ed07b56feccd1",
        "1da1f12af77fbbc5134108fb002a6bb5d9a851696cd4a937b39030c2914510c3",
    ),
    "R0253": (
        "0f7625f9532dae26187ca6e19307fb8841a83137cffc62cfca1f7948441c23ad",
        "f37d1badfdf053897702dc4f3814281c5e893ec2cd8dc38f68babfba49b17078",
    ),
    "R0265": (
        "0517dc6424b0b8f8cb535a4647c1eb0e9afd9fbdc185d2da284be15a31e92108",
        "b802a261b60dc4b66d5787da8ec79505887fe6d02fb820fe118f2330d554a98f",
    ),
    "R0443": (
        "dd917b218920d624afcc0bf06aba5586f92954b6de4a89ae152453774c19703f",
        "2483dc1e39b84f13954ecde2f4c24599b5f350041e12acb3ab5bc325e2baaab1",
    ),
    "R0490": (
        "04f132092df04fe6652f4590105c83661ba5d49483894b0cbe11d616c4dc6d4a",
        "c83e6acb8f5c922cd2bdde5287e2bc733eb248d2518b829cdfc4d5367e77df78",
    ),
    # Reviewed controls from the automatic migration inventory.
    "R0006": (
        "09d5119d3a2f873e0a2894f9df0a7013c04af863bfc4e65fd0ec29f6659f71dd",
        "c656ed664699a51d6898ebd994fae2f940f68c87d4c593eec97d7313083da10f",
    ),
    "R0007": (
        "fa2c9bf072172693b0a5acb6329e24a7ad6a6ec1b34c730e71b9a96ad9addcb1",
        "25da5d0175e70cee9fc49d3e18e48a7a41ee1f8eeeebc8823d6b96a5f38b01b1",
    ),
    "R0008": (
        "3fe259c7c50c59b4c530ce1a9ad0a2d7333dc571261face1134d7e9dce9562de",
        "288ea1f131fda3054df65ae5d5acfa4f0b6af6a1f4a805c42071d6d183f584a2",
    ),
    "R0009": (
        "0f5e2e48b5029f334d5bc33818eeac53d731966db65a300a19f70ebacb7d6013",
        "b4addb7cc95fa26787ae3cf2f77fddb0192b0619a9ff178c306f21a3c6c99e73",
    ),
    "R0010": (
        "d417857cb0b569b86caef5e399faf26b5cb96bee5269d349d4950f41cb8ba230",
        "bf5efecc872b1f01cbbc5b69b122930d5c1833fe9f6328abcd7027bd070c8d37",
    ),
    "R0211": (
        "f0e38a481420b79822314a5195fc223043b3cecef50a6581b9638aa7bf57609a",
        "1f1fa3647f411f2896e1d260ef86385be1b9a48dd79ed9e8031d7822c01ce0a8",
    ),
    "R0216": (
        "914da7fd17c444a0dbc8a6b9be2a19518608d61e819aef451605628ae62f00f7",
        "c71a9f090ac0146265c3f9bbd7a17aa09893c53e512395d1fec17a3c2a0ca0c1",
    ),
    "R0217": (
        "6d6e125558b59ea599da6fddeb3a386024a8f6f2088c6e4c8622af3afd143939",
        "50f6ecd92bc09fb2ed0db28c0a1f2d443eac1c2f43050553e34b18d63330d347",
    ),
    "R0491": (
        "9386c9a9ba4c1c6eeb3e1f6d163d0b48f49525b2a846e41e95e32102c144fa96",
        "7141549a02d9371d97954dc06980384f4973939e1d28de452df52e94ae5e5124",
    ),
    "R0493": (
        "73264f3c7b5214aaaec61f86c9ba5129b631187dfd159b15c0feb1e8fe2466fd",
        "a7819e557b1bb5ebd30d0769bdd8f0a460e645e8f570ad67290e3065553b4daf",
    ),
    "R0498": (
        "9dc309194f3cdf1883631aa8dae6b396cfe282903939695ab2019637e621d050",
        "0d55df4d3299409c9b226bbd18c5afe07ec8c648035ba8dd1386111da7c77b19",
    ),
}
INVENTORY_CONTROLS = (
    "R0006",
    "R0007",
    "R0008",
    "R0009",
    "R0010",
    "R0211",
    "R0216",
    "R0217",
    "R0491",
    "R0493",
    "R0498",
)
UPLOAD_CONTROLS = ("R0011", "R0015", "R0019", "R0021", "R0253", "R0265", "R0443", "R0490")
# Include partial rows, one full tile and the first two-stripe width.
TILE_SWEEP = (
    (1, 17),
    (33, 7),
    (63, 31),
    (64, 17),
    (255, 127),
    (129, 255),
    (257, 257),
    (4097, 9),
    (8191, 33),
    (31, 2047),
    (32, 2048),
    (33, 2049),
)
DISTANCE_MATRICES = ("R0126", "R0479", "R0483")
DISTANCE_VECTORS = ("R0125", "R0499", "R0478", "R0482", "R0435")
SHORT_LOSSES = (
    (63, 17),
    (64, 17),
    (65, 17),
    (32, 64),
    (33, 64),
    (254, 127),
    (255, 127),
    (256, 127),
    (255, 128),
    (255, 129),
)
ORDERED_BOUNDARIES = (
    (64, 17),
    (255, 127),
    (2048, 33),
    (2049, 40),
    (4095, 41),
    (4096, 41),
    (8193, 47),
    (16384, 48),
    (16385, 64),
    (4096, 65),
)
TALL_CONTROLS = ("R0012", "R0016", "R0020", "R0260", "R0266", "R0436", "R0477", "R0481")
TALL = (
    (511, 3),
    (512, 7),
    (2047, 2),
    (2048, 4),
    (2049, 8),
    (16385, 16),
    (32769, 9),
    (65535, 3),
    (65536, 2),
)
EXTRA = ((512, 128), (2048, 256), (8192, 128), (16384, 4), (3073, 129), *TALL, *ORDERED_BOUNDARIES)
MATRIX_CASES = ("R0174", "R0221", "R0251", "R0384")
MATRIX_EXTRA = ((64, 8), (3073, 129), (16384, 4))
MATRIX_LOSSES = ("R0321", "R0408", "R0460", "R0464", "R0468")
MATRIX_CONTROLS = ("R0209", "R0458", "R0471", "R0188")
VECTOR_CONTROLS = ("R0013", "R0259", "R0476", "R0492")
FALLBACK_CONTROLS = (
    "R0210",
    "R0454",
    "R0457",
    "R0480",
    "R0497",
    *MATRIX_CONTROLS,
    *VECTOR_CONTROLS,
    *UPLOAD_CONTROLS,
    *INVENTORY_CONTROLS,
    *TALL_CONTROLS,
    *DISTANCE_MATRICES,
    *DISTANCE_VECTORS,
)
# Exercise distinct tail widths as well as a vector tile boundary. Preserve
# the older shape order and random streams when extending the replay.
MATRIX_SWEEP = ((31, 17), (257, 128), (1601, 127))
VECTOR_SWEEP = ((2047,), (2048,), (2049,))


def _shapes(case):
    if case in INVENTORY_CONTROLS:
        if case in ("R0007", "R0211", "R0217", "R0491", "R0493", "R0498"):
            return ((31, 17), (64, 127), (33, 257))
        return VECTOR_SWEEP
    if case == "R0271":
        return ((65536,), (1048576,), (8191,), (8192,), (8193,), (262144,), (262145,))
    if case == "R0272":
        return (
            (256, 256),
            (4096, 256),
            *MATRIX_SWEEP,
            (1600, 127),
            (1601, 126),
            (1601, 128),
            (1602, 127),
            (512, 511),
            (512, 512),
            (512, 513),
            (127, 1601),
            (257, 791),
        )
    if case in ("R0463", "R0561"):
        short = VECTOR_SWEEP if case == "R0561" else ()
        widths = (127, 128, 129, 4095, 4096, 4097, 8191, 8192, 8193, 65537)
        return ((65536,), (1048576,), *short, *((n,) for n in widths))
    if case in UPLOAD_CONTROLS:
        if case in ("R0253", "R0443"):
            return ((64, 17), (255, 127), (33, 2049))
        return VECTOR_SWEEP
    if case in DISTANCE_MATRICES:
        return ((64, 17), (255, 127), (4096, 33))
    if case in DISTANCE_VECTORS:
        return ((1088,), (32385,), (2049,))
    if case in TALL_CONTROLS:
        return ((2049, 8), (65535, 3), (65536, 2))
    if case in MATRIX_LOSSES:
        return ((256, 256), (4096, 256), *MATRIX_SWEEP, *TALL, (65536, 1), *SHORT_LOSSES)
    if case in MATRIX_CASES:
        return ((256, 256), (4096, 256), *MATRIX_EXTRA, *MATRIX_SWEEP, *TILE_SWEEP)
    if case in MATRIX_CONTROLS:
        return ((256, 256), (4096, 256), MATRIX_SWEEP[0])
    if case in VECTOR_CONTROLS:
        return ((65536,), (1048576,), VECTOR_SWEEP[-1])
    if case in ("R0453", "R0485"):
        return ((256, 256), (4096, 256), *MATRIX_SWEEP)
    return ((65536,), (1048576,), *(VECTOR_SWEEP if case == "R0320" else ()))


TOTAL = 3 * len(sci.CASES) + len(EXTRA) + sum(1 + len(_shapes(key)) for key in REVIEWED)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(xs):
    return sha(b"".join(x.tobytes() for x in xs))


def programs(path, info):
    if sha(path.read_bytes()) != sci.ARCHIVE:
        raise ValueError("Expected the pinned NumPilot realworld-v2 archive")
    with ZipFile(path) as archive:
        for case in (*sci.CASES, *REVIEWED):
            (file,) = [
                p for p in archive.namelist() if f"/{case}_" in p and p.endswith("/program.py")
            ]
            src = archive.read(file).decode()
            key = sha(src.encode())
            if case in REVIEWED:
                expected, digest = REVIEWED[case]
                if key != expected:
                    raise ValueError(f"Source mismatch for {case}")
            else:
                digest = sci.MIGRATIONS[key]
            text = sci.migrate(src, info)
            if sha(text.encode()) != digest:
                raise ValueError(f"Unexpected migration for {case}")
            yield case, src, text


def original(src):
    # Preserve non-array arguments in place, including K before f0 in R0174.
    tree = ast.parse(src)
    fn = tree.body[2]
    scope = {"np": np}
    exec(compile(ast.Module(body=tree.body[2:-2], type_ignores=[]), "<driver>", "exec"), scope)
    args = [scope[node.id] for node in tree.body[-2].value.args]
    slots = [i for i, x in enumerate(args) if isinstance(x, np.ndarray)]
    initial = [args[i] for i in slots]

    def oracle(*xs):
        actual = args.copy()
        for i, value in zip(slots, xs, strict=True):
            actual[i] = value
        return scope[fn.name](*actual)

    return oracle, initial


def forward(case, text, initial):
    file = f"<{case}-{sha(text.encode())}>"
    linecache.cache[file] = len(text), None, text.splitlines(True), file
    scope = {"__name__": f"migrated_{case}"}
    exec(compile(text, file, "exec"), scope)
    for a, b in zip(initial, scope["build_inputs"](), strict=True):
        if a.dtype != b.dtype or not np.array_equal(a, b):
            raise ValueError(f"Input mismatch in {case}")
    return scope["forward"]


def data(case, initial):
    if case in sci.CASES:
        yield from sci.dataset(case, initial)
        if case == "R0562":
            for h, w in EXTRA:
                rng = np.random.default_rng([20261230, h, w])
                yield f"extra-{h}x{w}", [rng.uniform(-1, 1, (h, w)).astype("f")]
        return
    yield "original", initial
    for j, shape in enumerate(_shapes(case)):
        rng = np.random.default_rng([910, int(case[1:]), *shape])
        xs = []
        for k, x in enumerate(initial):
            # Retain the row broadcasts and keep square roots and divisors in domain.
            positive = (
                case == "R0209"
                or (case in ("R0463", "R0464", "R0468", "R0478", "R0479") and k == 0)
                or (case in ("R0174", "R0188", "R0471") and k == 1)
            )
            values = rng.uniform(0.25 if positive else -1, 1, size=shape[-x.ndim :])
            if case in ("R0490", "R0491", "R0492", "R0493"):
                # Keep exp(-sum(x**2)) away from underflow as the vector grows.
                values /= np.sqrt(values.size)
            if case == "R0253":
                values = np.abs(values) if k == 0 else rng.integers(1, 10, size=values.shape)
            if case in ("R0011", "R0012", "R0015", "R0016", "R0443") and k:
                # Keep the lower and upper clipping bounds in order.
                values = np.abs(values) * (-1 if k == 1 else 1)
            xs.append(values.astype("f"))
        label = (
            str(np.prod(shape))
            if j < 2
            and case
            not in (
                *INVENTORY_CONTROLS,
                *UPLOAD_CONTROLS,
                *TALL_CONTROLS,
                *DISTANCE_MATRICES,
                *DISTANCE_VECTORS,
            )
            else "extra-" + "x".join(map(str, shape))
        )
        yield label, xs


def compare_outputs(case, out, expected):
    """Compare scalar values only for reviewed keepdims migrations."""
    if expected.ndim == 0:
        matrix = case in (
            *MATRIX_LOSSES,
            *DISTANCE_MATRICES,
            "R0209",
            "R0471",
            "R0188",
            "R0217",
            "R0491",
            "R0436",
            "R0477",
        )
        shape = (1, 1) if matrix else (1,)
        if out.shape != shape or out.dtype != np.float32:
            raise ValueError(f"Unexpected reduction output in {case}: {out.shape} {out.dtype}")
        out = out.reshape(())
        if case in ("R0320", "R0321", "R0125", "R0126"):
            # The driver wraps the float32 result in float(). Widen only the
            # migrated value, never round the reference or accept a lower dtype.
            if expected.dtype != np.float64:
                raise ValueError(f"Expected a Python float in {case}")
            out = out.astype(np.float64)
    return out, expected


def benchmark(args):
    import ctypes
    import os
    import statistics
    import time

    import asnumpy as ap
    from asnumpy import _core

    if not hasattr(_core, "_normalize_host_tile"):
        raise RuntimeError("Rebuild AsNumpy with ASNUMPY_ENABLE_FUSION=ON")
    sync = ctypes.CDLL("libascendcl.so").aclrtSynchronizeDevice
    sync.argtypes = []
    sync.restype = ctypes.c_int
    info = {
        "archive": sci.ARCHIVE,
        "numpy": np.__version__,
        "policy": {k: os.getenv(k, "0") for k in ("ASNUMPY_910_STABLE", "ASNUMPY_910_COST")},
        "numpy_fp32": os.getenv("ASNUMPY_910_NUMPY_FP32", "0"),
        "warmup": args.warmup,
        "rounds": args.rounds,
    }
    rows = []
    for case, source, text in programs(args.archive, info):
        oracle, initial = original(source)
        eager = forward(case, text, initial)
        capture = time.perf_counter_ns()
        compiled = ap.compile(eager)
        capture_us = (time.perf_counter_ns() - capture) / 1000
        capture = time.perf_counter_ns()
        ap.compile(eager)
        repeat_us = (time.perf_counter_ns() - capture) / 1000
        for scale, xs in data(case, initial):
            before = fingerprint(xs)
            previous = compiled.template_cache_info()
            first = {}
            reference = oracle(*xs)
            expected = np.asarray(reference)
            output_contracts = {}
            timings = {"eager": [], "compiled": []}
            methods = (("eager", eager), ("compiled", compiled))
            for i in range(-args.warmup, args.rounds):
                for name, fn in methods[:: -1 if i % 2 else 1]:
                    start = time.perf_counter_ns()
                    out = fn(*xs).to_numpy()
                    if sync():
                        raise RuntimeError("Device synchronization failed")
                    elapsed = (time.perf_counter_ns() - start) / 1000
                    if i == -args.warmup:
                        first[name] = elapsed
                    if i >= 0:
                        timings[name].append(elapsed)
                    if i in (-args.warmup, args.rounds - 1):
                        output_contracts[name] = {
                            "shape": out.shape,
                            "dtype": str(out.dtype),
                            "strict": out.shape == expected.shape and out.dtype == expected.dtype,
                        }
                        out, expected = compare_outputs(case, out, expected)
                        if (
                            out.dtype != expected.dtype
                            or out.shape != expected.shape
                            or not np.isfinite(out).all()
                        ):
                            raise ValueError(f"Unexpected output for {case} {scale} {name}")
                        np.testing.assert_allclose(out, expected, rtol=5e-5, atol=5e-6)
                    del out
            if before != fingerprint(xs):
                raise RuntimeError("An input changed during measurement")
            us = {k: statistics.median(t) for k, t in timings.items()}
            plan = compiled.fusion_plan()
            if all(v == "1" for v in info["policy"].values()) and bool(plan) == (
                case in FALLBACK_CONTROLS
            ):
                raise RuntimeError(f"Unexpected route in {case} {scale}")
            if info["policy"]["ASNUMPY_910_COST"] == "1" and case in MATRIX_LOSSES:
                if [s["kind"] for s in plan] != ["matrix_mean"]:
                    raise RuntimeError(f"Missing matrix reduction in {case} {scale}")
            current = compiled.template_cache_info()
            rows.append(
                {
                    "case": case,
                    "scale": scale,
                    "input_sha256": before,
                    "reference": {
                        "type": type(reference).__name__,
                        "shape": expected.shape,
                        "dtype": str(expected.dtype),
                    },
                    "outputs": output_contracts,
                    "source_sha256": sha(source.encode()),
                    "migration_sha256": sha(text.encode()),
                    "capture_us_per_function": capture_us,
                    "repeat_compile_us_per_function": repeat_us,
                    "first_call_us": first,
                    "template_hits": current.hits - previous.hits,
                    "template_misses": current.misses - previous.misses,
                    "median_us": us,
                    "samples_us": timings,
                    "plan": plan,
                    "fallback_control": case in FALLBACK_CONTROLS,
                    "cost_eager": not plan
                    and case not in FALLBACK_CONTROLS
                    and info["policy"]["ASNUMPY_910_COST"] == "1",
                }
            )
            print(case, scale, us, [s["kind"] for s in plan] or ["fallback"])
    if len(rows) != TOTAL:
        raise RuntimeError("Incomplete run")
    args.output.write_text(json.dumps({"info": info, "rows": rows}, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=30)
    opts = parser.parse_args()
    if opts.rounds < 1 or opts.warmup < 1:
        parser.error("Both counts must be positive")
    if opts.output.resolve() == opts.archive.resolve():
        parser.error("The output must differ from the input archive")
    benchmark(opts)
