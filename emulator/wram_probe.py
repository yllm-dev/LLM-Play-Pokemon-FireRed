from __future__ import annotations

import struct
from typing import Protocol

from emulator.base import PartyMember, WramSnapshot

# Verified Pokémon FireRed (US BPRE v1.0 / v1.1 & BPRE-based Simplified Chinese ROM) WRAM constants
# Source: pret/pokefirered `include/global.h`, `include/constants/flags.h`, `include/pokemon.h`
EWRAM_START = 0x02000000
EWRAM_END = 0x02040000
IWRAM_START = 0x03000000
IWRAM_END = 0x03008000

ADDR_SAVE_BLOCK_1_PTR = 0x03005008
ADDR_SAVE_BLOCK_2_PTR = 0x0300500C
ADDR_PLAYER_PARTY_COUNT = 0x02024029
ADDR_PLAYER_PARTY = 0x02024284
PARTY_MON_STRIDE = 100  # sizeof(struct Pokemon) == 0x64

# Offsets relative to SaveBlock1 base
SB1_POS_X = 0x0000  # s16
SB1_POS_Y = 0x0002  # s16
SB1_MAP_GROUP = 0x0004  # u8
SB1_MAP_NUM = 0x0005  # u8
SB1_PARTY_COUNT = 0x0034  # u8
SB1_MONEY = 0x0290  # u32 (XOR-encrypted with SaveBlock2->encryptionKey!)
SB1_FLAGS_OFFSET = 0x0EE0
# SYS_FLAGS = 0x800; FLAG_BADGE01_GET..FLAG_BADGE08_GET = 0x820..0x827 -> byte 0x820 >> 3 = 0x104
SB1_BADGE_BYTE_OFFSET = SB1_FLAGS_OFFSET + (0x820 >> 3)  # 0x0FE4

# Offset relative to SaveBlock2 base (`gSaveBlock2Ptr->encryptionKey`)
SB2_ENCRYPTION_KEY_OFFSET = 0x0F20

KANTO_BADGE_NAMES: tuple[str, ...] = (
    "Boulder",
    "Cascade",
    "Thunder",
    "Rainbow",
    "Soul",
    "Marsh",
    "Volcano",
    "Earth",
)

# Gen 3 BoxPokemon encrypted substructure ordering (`personality % 24`)
# G = Growth (species_id at offset 0), A = Attacks, E = EVs, M = Misc
_SUBSTRUCT_ORDERS: tuple[str, ...] = (
    "GAEM", "GAME", "GEAM", "GEMA", "GMAE", "GMEA",
    "AGEM", "AGME", "AEGM", "AEMG", "AMGE", "AMEG",
    "EGAM", "EGMA", "EAGM", "EAMG", "EMGA", "EMAG",
    "MGAE", "MGEA", "MAGE", "MAEG", "MEGA", "MEAG",
)

# Bilingual FireRed Kanto + Sevii Islands map lookup `(map_group, map_num)`
FIRERED_MAP_NAMES: dict[tuple[int, int], str] = {
    # Dungeons & Caves (group 1)
    (1, 0): "常青森林 (Viridian Forest)",
    (1, 1): "月见山 1F (Mt. Moon 1F)",
    (1, 2): "月见山 B1F (Mt. Moon B1F)",
    (1, 3): "月见山 B2F (Mt. Moon B2F)",
    (1, 4): "圣特安奴号 1F (S.S. Anne 1F)",
    (1, 5): "圣特安奴号 2F (S.S. Anne 2F)",
    (1, 6): "圣特安奴号 3F (S.S. Anne 3F)",
    (1, 7): "圣特安奴号 B1F (S.S. Anne B1F)",
    (1, 8): "圣特安奴号 甲板 (S.S. Anne Deck)",
    (1, 10): "圣特安奴号 船长室 (S.S. Anne Captain's Office)",
    (1, 25): "地鼠洞穴 B1F (Diglett's Cave B1F)",
    (1, 26): "冠军之路 1F (Victory Road 1F)",
    (1, 27): "冠军之路 2F (Victory Road 2F)",
    (1, 28): "冠军之路 3F (Victory Road 3F)",
    (1, 29): "火箭队基地 B1F (Rocket Hideout B1F)",
    (1, 30): "火箭队基地 B2F (Rocket Hideout B2F)",
    (1, 31): "火箭队基地 B3F (Rocket Hideout B3F)",
    (1, 32): "火箭队基地 B4F (Rocket Hideout B4F)",
    (1, 34): "西尔佛公司 1F (Silph Co. 1F)",
    (1, 35): "西尔佛公司 2F (Silph Co. 2F)",
    (1, 36): "西尔佛公司 3F (Silph Co. 3F)",
    (1, 37): "西尔佛公司 4F (Silph Co. 4F)",
    (1, 38): "西尔佛公司 5F (Silph Co. 5F)",
    (1, 39): "西尔佛公司 6F (Silph Co. 6F)",
    (1, 40): "西尔佛公司 7F (Silph Co. 7F)",
    (1, 41): "西尔佛公司 8F (Silph Co. 8F)",
    (1, 42): "西尔佛公司 9F (Silph Co. 9F)",
    (1, 43): "西尔佛公司 10F (Silph Co. 10F)",
    (1, 44): "西尔佛公司 11F (Silph Co. 11F)",
    (1, 46): "宝可梦屋敷 1F (Pokémon Mansion 1F)",
    (1, 47): "宝可梦屋敷 2F (Pokémon Mansion 2F)",
    (1, 48): "宝可梦屋敷 3F (Pokémon Mansion 3F)",
    (1, 49): "宝可梦屋敷 B1F (Pokémon Mansion B1F)",
    (1, 50): "狩猎地带 中央区 (Safari Zone Center)",
    (1, 51): "狩猎地带 东区 (Safari Zone East)",
    (1, 52): "狩猎地带 北区 (Safari Zone North)",
    (1, 53): "狩猎地带 西区 (Safari Zone West)",
    (1, 58): "岩山隧道 1F (Rock Tunnel 1F)",
    (1, 59): "岩山隧道 B1F (Rock Tunnel B1F)",
    (1, 60): "双子岛 1F (Seafoam Islands 1F)",
    (1, 61): "双子岛 B1F (Seafoam Islands B1F)",
    (1, 62): "双子岛 B2F (Seafoam Islands B2F)",
    (1, 63): "双子岛 B3F (Seafoam Islands B3F)",
    (1, 64): "双子岛 B4F (Seafoam Islands B4F)",
    (1, 65): "宝可梦塔 1F (Pokémon Tower 1F)",
    (1, 66): "宝可梦塔 2F (Pokémon Tower 2F)",
    (1, 67): "宝可梦塔 3F (Pokémon Tower 3F)",
    (1, 68): "宝可梦塔 4F (Pokémon Tower 4F)",
    (1, 69): "宝可梦塔 5F (Pokémon Tower 5F)",
    (1, 70): "宝可梦塔 6F (Pokémon Tower 6F)",
    (1, 71): "宝可梦塔 7F (Pokémon Tower 7F)",
    (1, 72): "无人发电厂 (Power Plant)",
    (1, 73): "灯火山 外侧 (Mt. Ember Exterior)",
    (1, 80): "树果森林 (Berry Forest)",
    # Overworld Towns, Cities & Routes (group 3)
    (3, 0): "真新镇 (Pallet Town)",
    (3, 1): "常青市/常磐市 (Viridian City)",
    (3, 2): "深灰市/尼比市 (Pewter City)",
    (3, 3): "华蓝市 (Cerulean City)",
    (3, 4): "紫苑镇 (Lavender Town)",
    (3, 5): "枯叶市 (Vermilion City)",
    (3, 6): "玉虹市/彩虹市 (Celadon City)",
    (3, 7): "浅红市 (Fuchsia City)",
    (3, 8): "红莲岛 (Cinnabar Island)",
    (3, 9): "石英高原 (Indigo Plateau)",
    (3, 10): "金黄市/黄金市 (Saffron City)",
    (3, 12): "第1岛 (One Island)",
    (3, 13): "第2岛 (Two Island)",
    (3, 14): "第3岛 (Three Island)",
    (3, 19): "1号道路 (Route 1)",
    (3, 20): "2号道路 (Route 2)",
    (3, 21): "3号道路 (Route 3)",
    (3, 22): "4号道路 (Route 4)",
    (3, 23): "5号道路 (Route 5)",
    (3, 24): "6号道路 (Route 6)",
    (3, 25): "7号道路 (Route 7)",
    (3, 26): "8号道路 (Route 8)",
    (3, 27): "9号道路 (Route 9)",
    (3, 28): "10号道路 (Route 10)",
    (3, 29): "11号道路 (Route 11)",
    (3, 30): "12号道路 (Route 12)",
    (3, 31): "13号道路 (Route 13)",
    (3, 32): "14号道路 (Route 14)",
    (3, 33): "15号道路 (Route 15)",
    (3, 34): "16号道路 (Route 16)",
    (3, 35): "17号道路 (Route 17)",
    (3, 36): "18号道路 (Route 18)",
    (3, 37): "19号水路 (Route 19)",
    (3, 38): "20号水路 (Route 20)",
    (3, 39): "21号水路 (Route 21)",
    (3, 40): "22号道路 (Route 22)",
    (3, 41): "23号道路 (Route 23)",
    (3, 42): "24号道路 (Route 24)",
    (3, 43): "25号道路 (Route 25)",
    # Pallet Town Interiors (group 4)
    (4, 0): "主角家 1F (Player's House 1F)",
    (4, 1): "主角家 2F (Player's House 2F)",
    (4, 2): "劲敌家 (Rival's House)",
    (4, 3): "大木研究所 (Oak's Lab)",
    # Viridian City Interiors (group 5)
    (5, 0): "常青民宅 (Viridian House)",
    (5, 1): "常青道馆 (Viridian Gym)",
    (5, 2): "常青训练家学校 (Viridian School)",
    (5, 3): "常青友好商店 (Viridian PokéMart)",
    (5, 4): "常青宝可梦中心 1F (Viridian Pokémon Center 1F)",
    # Pewter City Interiors (group 6)
    (6, 0): "深灰科学博物馆 1F (Pewter Museum 1F)",
    (6, 2): "深灰道馆/尼比道馆 (Pewter Gym)",
    (6, 3): "深灰友好商店 (Pewter PokéMart)",
    (6, 5): "深灰宝可梦中心 1F (Pewter Pokémon Center 1F)",
    # Cerulean / Vermilion / Celadon / Fuchsia / Saffron / Cinnabar Gyms & Key Centers
    (7, 4): "华蓝道馆 (Cerulean Gym)",
    (7, 3): "华蓝宝可梦中心 1F (Cerulean Pokémon Center 1F)",
    (9, 4): "枯叶道馆 (Vermilion Gym)",
    (9, 2): "枯叶宝可梦中心 1F (Vermilion Pokémon Center 1F)",
    (10, 12): "玉虹道馆 (Celadon Gym)",
    (10, 10): "玉虹宝可梦中心 1F (Celadon Pokémon Center 1F)",
    (11, 2): "浅红道馆 (Fuchsia Gym)",
    (11, 4): "浅红宝可梦中心 1F (Fuchsia Pokémon Center 1F)",
    (12, 0): "红莲道馆 (Cinnabar Gym)",
    (12, 6): "红莲宝可梦中心 1F (Cinnabar Pokémon Center 1F)",
    (13, 0): "石英高原宝可梦中心 (Indigo Plateau Pokémon Center)",
    (14, 1): "金黄道馆 (Saffron Gym)",
    (14, 5): "金黄宝可梦中心 1F (Saffron Pokémon Center 1F)",
    # Indigo Plateau League Chambers (group 1)
    (1, 84): "四天王科拿房间 (Lorelei's Room)",
    (1, 85): "四天王希巴房间 (Bruno's Room)",
    (1, 86): "四天王菊子房间 (Agatha's Room)",
    (1, 87): "四天王渡房间 (Lance's Room)",
    (1, 88): "冠军房间 (Champion's Room)",
}

# Complete Kanto #1–#151 bilingual species table (Gen 3 internal IDs 1..151 match National Dex)
KANTO_SPECIES: dict[int, str] = {
    1: "妙蛙种子 (Bulbasaur)", 2: "妙蛙草 (Ivysaur)", 3: "妙蛙花 (Venusaur)",
    4: "小火龙 (Charmander)", 5: "火恐龙 (Charmeleon)", 6: "喷火龙 (Charizard)",
    7: "杰尼龟 (Squirtle)", 8: "卡咪龟 (Wartortle)", 9: "水箭龟 (Blastoise)",
    10: "绿毛虫 (Caterpie)", 11: "铁甲蛹 (Metapod)", 12: "巴大蝶 (Butterfree)",
    13: "独角虫 (Weedle)", 14: "铁壳蛹 (Kakuna)", 15: "大针蜂 (Beedrill)",
    16: "波波 (Pidgey)", 17: "比比鸟 (Pidgeotto)", 18: "大比鸟 (Pidgeot)",
    19: "小拉达 (Rattata)", 20: "拉达 (Raticate)",
    21: "烈雀 (Spearow)", 22: "大嘴雀 (Fearow)",
    23: "阿柏蛇 (Ekans)", 24: "阿柏怪 (Arbok)",
    25: "皮卡丘 (Pikachu)", 26: "雷丘 (Raichu)",
    27: "穿山鼠 (Sandshrew)", 28: "穿山王 (Sandslash)",
    29: "尼多兰 (Nidoran♀)", 30: "尼多娜 (Nidorina)", 31: "尼多后 (Nidoqueen)",
    32: "尼多朗 (Nidoran♂)", 33: "尼多力诺 (Nidorino)", 34: "尼多王 (Nidoking)",
    35: "皮皮 (Clefairy)", 36: "皮可西 (Clefable)",
    37: "六尾 (Vulpix)", 38: "九尾 (Ninetales)",
    39: "胖丁 (Jigglypuff)", 40: "胖可丁 (Wigglytuff)",
    41: "超音蝠 (Zubat)", 42: "大嘴蝠 (Golbat)",
    43: "走路草 (Oddish)", 44: "臭臭花 (Gloom)", 45: "霸王花 (Vileplume)",
    46: "派拉斯 (Paras)", 47: "派拉斯特 (Parasect)",
    48: "毛球 (Venonat)", 49: "摩鲁蛾 (Venomoth)",
    50: "地鼠 (Diglett)", 51: "三地鼠 (Dugtrio)",
    52: "喵喵 (Meowth)", 53: "猫老大 (Persian)",
    54: "可达鸭 (Psyduck)", 55: "哥达鸭 (Golduck)",
    56: "猴怪 (Mankey)", 57: "火暴猴 (Primeape)",
    58: "卡蒂狗 (Growlithe)", 59: "风速狗 (Arcanine)",
    60: "蚊香蝌蚪 (Poliwag)", 61: "蚊香君 (Poliwhirl)", 62: "蚊香泳士 (Poliwrath)",
    63: "凯西 (Abra)", 64: "勇吉拉 (Kadabra)", 65: "胡地 (Alakazam)",
    66: "腕力 (Machop)", 67: "豪力 (Machoke)", 68: "怪力 (Machamp)",
    69: "喇叭芽 (Bellsprout)", 70: "口呆花 (Weepinbell)", 71: "大食花 (Victreebel)",
    72: "玛瑙水母 (Tentacool)", 73: "毒刺水母 (Tentacruel)",
    74: "小拳石 (Geodude)", 75: "隆隆石 (Graveler)", 76: "隆隆岩 (Golem)",
    77: "小火马 (Ponyta)", 78: "烈焰马 (Rapidash)",
    79: "呆呆兽 (Slowpoke)", 80: "呆壳兽 (Slowbro)",
    81: "小磁怪 (Magnemite)", 82: "三合一磁怪 (Magneton)",
    83: "大葱鸭 (Farfetch'd)", 84: "嘟嘟 (Doduo)", 85: "嘟嘟利 (Dodrio)",
    86: "小海狮 (Seel)", 87: "白海狮 (Dewgong)",
    88: "臭泥 (Grimer)", 89: "臭臭泥 (Muk)",
    90: "大舌贝 (Shellder)", 91: "刺甲贝 (Cloyster)",
    92: "鬼斯 (Gastly)", 93: "鬼斯通 (Haunter)", 94: "耿鬼 (Gengar)",
    95: "大岩蛇 (Onix)",
    96: "催眠貘 (Drowzee)", 97: "引梦貘人 (Hypno)",
    98: "大钳蟹 (Krabby)", 99: "巨钳蟹 (Kingler)",
    100: "霹雳电球 (Voltorb)", 101: "顽皮雷弹 (Electrode)",
    102: "蛋蛋 (Exeggcute)", 103: "椰蛋树 (Exeggutor)",
    104: "卡拉卡拉 (Cubone)", 105: "嘎啦嘎啦 (Marowak)",
    106: "飞腿郎 (Hitmonlee)", 107: "快拳郎 (Hitmonchan)",
    108: "大舌头 (Lickitung)", 109: "瓦斯弹 (Koffing)", 110: "双弹瓦斯 (Weezing)",
    111: "独角犀牛 (Rhyhorn)", 112: "钻角犀兽 (Rhydon)",
    113: "吉利蛋 (Chansey)", 114: "蔓藤怪 (Tangela)", 115: "袋兽 (Kangaskhan)",
    116: "墨海马 (Horsea)", 117: "海刺龙 (Seadra)",
    118: "角金鱼 (Goldeen)", 119: "金鱼王 (Seaking)",
    120: "海星星 (Staryu)", 121: "宝石海星 (Starmie)",
    122: "魔墙人偶 (Mr. Mime)", 123: "飞天螳螂 (Scyther)", 124: "迷唇姐 (Jynx)",
    125: "电击兽 (Electabuzz)", 126: "鸭嘴火兽 (Magmar)", 127: "凯罗斯 (Pinsir)",
    128: "肯泰罗 (Tauros)", 129: "鲤鱼王 (Magikarp)", 130: "暴鲤龙 (Gyarados)",
    131: "拉普拉斯/乘龙 (Lapras)", 132: "百变怪 (Ditto)",
    133: "伊布 (Eevee)", 134: "水伊布 (Vaporeon)", 135: "雷伊布 (Jolteon)", 136: "火伊布 (Flareon)",
    137: "多边兽 (Porygon)", 138: "菊石兽 (Omanyte)", 139: "多刺菊石兽 (Omastar)",
    140: "化石盔 (Kabuto)", 141: "镰刀盔 (Kabutops)", 142: "化石翼龙 (Aerodactyl)",
    143: "卡比兽 (Snorlax)", 144: "急冻鸟 (Articuno)", 145: "闪电鸟 (Zapdos)",
    146: "火焰鸟 (Moltres)", 147: "迷你龙 (Dratini)", 148: "哈克龙 (Dragonair)",
    149: "快龙 (Dragonite)", 150: "超梦 (Mewtwo)", 151: "梦幻 (Mew)",
}


class MemoryReader(Protocol):
    def read_bytes(self, address: int, length: int) -> bytes | None: ...


def decode_gen3_species_id(mon_bytes: bytes) -> int:
    """Decrypt Gen 3 `struct BoxPokemon` Growth substructure to retrieve internal species ID."""
    if len(mon_bytes) < 0x50:
        return 0
    personality, ot_id = struct.unpack_from("<II", mon_bytes, 0x00)
    if personality == 0 and ot_id == 0:
        return 0
    order = _SUBSTRUCT_ORDERS[personality % 24]
    growth_idx = order.index("G")
    sub_offset = 0x20 + growth_idx * 12
    encrypted_word = struct.unpack_from("<I", mon_bytes, sub_offset)[0]
    decrypted_word = encrypted_word ^ (personality ^ ot_id)
    return decrypted_word & 0xFFFF


def decode_badges(badge_mask: int) -> list[str]:
    return [name for idx, name in enumerate(KANTO_BADGE_NAMES) if (badge_mask & (1 << idx))]


def resolve_map_name(map_group: int, map_num: int) -> str:
    return FIRERED_MAP_NAMES.get((map_group, map_num), f"Map({map_group},{map_num})")


def resolve_species_name(species_id: int) -> str:
    if species_id <= 0:
        return "Egg/Empty"
    return KANTO_SPECIES.get(species_id, f"Pokemon#{species_id}")


class FireRedWramProbe:
    """Read-only Pokémon FireRed (BPRE US/CHS) WRAM state extractor."""

    def __init__(self, reader: MemoryReader) -> None:
        self.reader = reader

    def _read_u8(self, addr: int) -> int | None:
        raw = self.reader.read_bytes(addr, 1)
        return raw[0] if raw and len(raw) == 1 else None

    def _read_u32(self, addr: int) -> int | None:
        raw = self.reader.read_bytes(addr, 4)
        return struct.unpack("<I", raw)[0] if raw and len(raw) == 4 else None

    def _read_decrypted_money(self, sb1_ptr: int) -> int:
        raw_money = self._read_u32(sb1_ptr + SB1_MONEY) or 0
        sb2_ptr = self._read_u32(ADDR_SAVE_BLOCK_2_PTR)
        if sb2_ptr is not None and (EWRAM_START <= sb2_ptr <= EWRAM_END - 0x1000):
            enc_key = self._read_u32(sb2_ptr + SB2_ENCRYPTION_KEY_OFFSET) or 0
            if enc_key != 0:
                decrypted = (raw_money ^ enc_key) & 0xFFFFFFFF
                if decrypted <= 999999:
                    return int(decrypted)
        return int(raw_money)

    def read_snapshot(self) -> WramSnapshot:
        sb1_ptr = self._read_u32(ADDR_SAVE_BLOCK_1_PTR)
        if sb1_ptr is None or not (EWRAM_START <= sb1_ptr <= EWRAM_END - 0x2000):
            return WramSnapshot(in_game=False, source="wram")

        header = self.reader.read_bytes(sb1_ptr, 8)
        if not header or len(header) < 8:
            return WramSnapshot(in_game=False, source="wram")

        x, y = struct.unpack_from("<hh", header, SB1_POS_X)
        map_group = header[SB1_MAP_GROUP]
        map_num = header[SB1_MAP_NUM]

        # Sanity check coordinates during title/boot uninitialized RAM
        if map_group == 0 and map_num == 0 and x == 0 and y == 0:
            return WramSnapshot(in_game=False, source="wram")

        badge_byte = self._read_u8(sb1_ptr + SB1_BADGE_BYTE_OFFSET) or 0
        money = self._read_decrypted_money(sb1_ptr)

        raw_count = self._read_u8(ADDR_PLAYER_PARTY_COUNT)
        if raw_count is None or raw_count > 6:
            raw_count = self._read_u8(sb1_ptr + SB1_PARTY_COUNT) or 0
        party_count = max(0, min(6, raw_count))

        party: list[PartyMember] = []
        if party_count > 0:
            party_blob = self.reader.read_bytes(ADDR_PLAYER_PARTY, party_count * PARTY_MON_STRIDE)
            if party_blob and len(party_blob) == party_count * PARTY_MON_STRIDE:
                for idx in range(party_count):
                    chunk = party_blob[idx * PARTY_MON_STRIDE : (idx + 1) * PARTY_MON_STRIDE]
                    species_id = decode_gen3_species_id(chunk)
                    status = struct.unpack_from("<I", chunk, 0x50)[0]
                    level = chunk[0x54]
                    hp, max_hp = struct.unpack_from("<HH", chunk, 0x56)
                    if species_id == 0 and max_hp == 0:
                        continue
                    party.append(
                        PartyMember(
                            slot=idx + 1,
                            species_id=species_id,
                            species_name=resolve_species_name(species_id),
                            level=int(level),
                            hp=int(hp),
                            max_hp=int(max_hp),
                            status=int(status),
                        )
                    )

        return WramSnapshot(
            in_game=True,
            map_group=int(map_group),
            map_num=int(map_num),
            map_name=resolve_map_name(int(map_group), int(map_num)),
            x=int(x),
            y=int(y),
            party_count=len(party),
            party=party,
            badge_mask=int(badge_byte),
            badges=decode_badges(int(badge_byte)),
            money=money,
            source="wram",
        )
