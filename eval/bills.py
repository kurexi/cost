from datetime import date, timedelta

from locales import LOCALES
from novel_names import ZH_STEM, drawn, ja_stem, latin_stem, real_names

CATEGORY = "bills"
SERVICES = ("energy", "internet", "mobile")
VARYING = ("energy",)
SWING = (0.7, 1.35)
LATER_START_SHARE = 0.25
EMAIL_SHARE = 0.25
UNNAMED_SHARE = 0.6
UNNAMED = ("reference", "amount")

PROVIDERS = {
    "en-GB": {"energy": ["British Gas", "Octopus Energy", "ScottishPower"],
              "internet": ["BT Broadband", "Virgin Media", "Sky Broadband"],
              "mobile": ["giffgaff", "Vodafone", "Lebara"]},
    "en-US": {"energy": ["Con Edison", "Duke Energy", "Georgia Power"],
              "internet": ["Xfinity", "Spectrum", "Verizon Fios"],
              "mobile": ["T-Mobile", "Mint Mobile", "Cricket Wireless"]},
    "zh": {"energy": ["国家电网", "南方电网"], "internet": ["长城宽带", "中国电信"], "mobile": ["中国移动", "中国联通"]},
    "ja": {"energy": ["東京電力", "関西電力", "東京ガス"], "internet": ["NTT東日本", "ビッグローブ光", "ニフティ光"],
           "mobile": ["NTTドコモ", "ソフトバンク", "楽天モバイル"]},
    "fr": {"energy": ["Engie", "Ekwateur"], "internet": ["Orange", "Freebox", "SFR Fibre"],
           "mobile": ["Bouygues Telecom", "Sosh", "Prixtel"]},
    "es": {"energy": ["Iberdrola", "Endesa", "Naturgy"], "internet": ["Movistar Fibra", "Jazztel"],
           "mobile": ["Pepephone", "Yoigo", "Simyo"]},
    "de": {"energy": ["Vattenfall", "EnBW Energie", "Stadtwerke Köln"],
           "internet": ["Telekom Festnetz", "NetCologne"], "mobile": ["Congstar", "Aldi Talk", "Blau Mobilfunk"]},
}
INVENTED = {
    "en-GB": {"energy": ["{stem} Energy", "{stem} Power"], "internet": ["{stem} Broadband", "{stem} Fibre"],
              "mobile": ["{stem} Mobile"]},
    "en-US": {"energy": ["{stem} Energy", "{stem} Electric"], "internet": ["{stem} Internet", "{stem} Fiber"],
              "mobile": ["{stem} Wireless", "{stem} Mobile"]},
    "zh": {"energy": ["{stem}电力", "{stem}燃气"], "internet": ["{stem}宽带"], "mobile": ["{stem}通信"]},
    "ja": {"energy": ["{stem}電力", "{stem}ガス"], "internet": ["{stem}光"], "mobile": ["{stem}モバイル"]},
    "fr": {"energy": ["{stem} Énergie", "{stem} Électricité"], "internet": ["{stem} Fibre"],
           "mobile": ["{stem} Mobile", "{stem} Télécom"]},
    "es": {"energy": ["{stem} Energía", "Eléctrica {stem}"], "internet": ["{stem} Fibra"], "mobile": ["{stem} Móvil"]},
    "de": {"energy": ["Stadtwerke {stem}", "{stem} Energie"], "internet": ["{stem} Glasfaser"],
           "mobile": ["{stem} Mobilfunk"]},
}
PRICES = {
    "en-GB": {"energy": (60, 160), "internet": (22, 45), "mobile": (8, 30)},
    "en-US": {"energy": (70, 220), "internet": (45, 90), "mobile": (15, 75)},
    "zh": {"energy": (80, 350), "internet": (59, 129), "mobile": (29, 129)},
    "ja": {"energy": (4000, 14000), "internet": (3800, 6800), "mobile": (1000, 8500)},
    "fr": {"energy": (50, 140), "internet": (25, 45), "mobile": (7, 30)},
    "es": {"energy": (45, 130), "internet": (25, 45), "mobile": (7, 30)},
    "de": {"energy": (55, 150), "internet": (25, 50), "mobile": (7, 30)},
}
TEMPLATES = {
    "en-GB": {
        "email": ["Your {merchant} bill has been paid\nAccount number: {reference}\nPayment date: {date}\n"
                  "Amount paid: {amount}\n\nThank you. We'll take your next payment automatically."],
        "named": ["{instrument}: a Direct Debit of {amount} to {merchant} left your account on {day}. Ref {reference}.",
                  "{instrument}\nDirect Debit · {merchant}\n-{amount} · {day}\nReference {reference}"],
        "reference": ["{instrument}: a Direct Debit of {amount} left your account on {day}. Ref {reference}.",
                      "{instrument}\nDirect Debit\n-{amount} · {day}\nReference {reference}"],
        "amount": ["{instrument}: a Direct Debit of {amount} left your account on {day}.",
                   "{instrument}\nDirect Debit\n-{amount} · {day}"],
    },
    "en-US": {
        "email": ["Thanks for your {merchant} payment\nAccount number: {reference}\nPayment date: {date}\n"
                  "Amount paid: {amount}\n\nAutoPay is on, so there's nothing else to do."],
        "named": ["{instrument}: Your automatic payment of {amount} to {merchant} posted on {day}. ID {reference}.",
                  "{instrument} alert\nAutoPay: {merchant}\n-{amount} on {day}\nID {reference}"],
        "reference": ["{instrument}: Your automatic payment of {amount} posted on {day}. ID {reference}.",
                      "{instrument} alert\nAutoPay\n-{amount} on {day}\nID {reference}"],
        "amount": ["{instrument}: Your automatic payment of {amount} posted on {day}.",
                   "{instrument} alert\nAutoPay\n-{amount} on {day}"],
    },
    "zh": {
        "email": ["【{merchant}】缴费成功通知\n户号：{reference}\n缴费日期：{date}\n实缴金额：{amount}\n\n"
                  "感谢您的使用，下月将继续自动扣款。"],
        "named": ["【{instrument}】您的账户于{day}自动扣款{amount}，收款方：{merchant}，协议号{reference}。",
                  "【{instrument}】代扣通知：{merchant}，{amount}，扣款日{day}，协议号{reference}。"],
        "reference": ["【{instrument}】您的账户于{day}自动扣款{amount}，协议号{reference}。",
                      "【{instrument}】代扣通知：{amount}，扣款日{day}，协议号{reference}。"],
        "amount": ["【{instrument}】您的账户于{day}自动扣款{amount}。", "【{instrument}】代扣通知：{amount}，扣款日{day}。"],
    },
    "ja": {
        "email": ["【{merchant}】お支払い完了のお知らせ\nお客様番号：{reference}\nお支払日：{date}\nお支払金額：{amount}\n\n"
                  "次回も自動でお引き落としいたします。"],
        "named": ["【{instrument}】口座振替のお知らせ\n振替日：{day}\nお引落先：{merchant}\n金額：{amount}\n"
                  "お客様番号：{reference}",
                  "{instrument}：{day}に{merchant}へ{amount}の自動引き落としがありました（お客様番号{reference}）"],
        "reference": ["【{instrument}】口座振替のお知らせ\n振替日：{day}\n金額：{amount}\nお客様番号：{reference}",
                      "{instrument}：{day}に{amount}の自動引き落としがありました（お客様番号{reference}）"],
        "amount": ["【{instrument}】口座振替のお知らせ\n振替日：{day}\n金額：{amount}",
                   "{instrument}：{day}に{amount}の自動引き落としがありました"],
    },
    "fr": {
        "email": ["Votre facture {merchant} est réglée\nN° de client : {reference}\nDate du paiement : {date}\n"
                  "Montant réglé : {amount}\n\nMerci. Le prochain prélèvement sera automatique."],
        "named": ["{instrument} : prélèvement de {amount} par {merchant} le {day}. Réf. {reference}.",
                  "{instrument}\nPrélèvement : {merchant}\n-{amount} · {day}\nRéférence {reference}"],
        "reference": ["{instrument} : prélèvement de {amount} le {day}. Réf. {reference}.",
                      "{instrument}\nPrélèvement\n-{amount} · {day}\nRéférence {reference}"],
        "amount": ["{instrument} : prélèvement de {amount} le {day}.", "{instrument}\nPrélèvement\n-{amount} · {day}"],
    },
    "es": {
        "email": ["Tu factura de {merchant} está pagada\nN.º de cliente: {reference}\nFecha de pago: {date}\n"
                  "Importe pagado: {amount}\n\nGracias. El próximo recibo se cobrará automáticamente."],
        "named": ["{instrument}: recibo de {merchant} por {amount} cargado el {day}. Ref. {reference}.",
                  "{instrument}\nRecibo domiciliado: {merchant}\n-{amount} · {day}\nReferencia {reference}"],
        "reference": ["{instrument}: recibo de {amount} cargado el {day}. Ref. {reference}.",
                      "{instrument}\nRecibo domiciliado\n-{amount} · {day}\nReferencia {reference}"],
        "amount": ["{instrument}: recibo de {amount} cargado el {day}.",
                   "{instrument}\nRecibo domiciliado\n-{amount} · {day}"],
    },
    "de": {
        "email": ["Ihre Rechnung von {merchant} ist bezahlt\nKundennummer: {reference}\nZahlungsdatum: {date}\n"
                  "Gezahlter Betrag: {amount}\n\nVielen Dank. Den nächsten Betrag buchen wir automatisch ab."],
        "named": ["{instrument}: Lastschrift von {merchant} über {amount} am {day} abgebucht. Ref. {reference}",
                  "{instrument}\nLastschrift: {merchant}\n-{amount} · {day}\nReferenz {reference}"],
        "reference": ["{instrument}: Lastschrift über {amount} am {day} abgebucht. Ref. {reference}",
                      "{instrument}\nLastschrift\n-{amount} · {day}\nReferenz {reference}"],
        "amount": ["{instrument}: Lastschrift über {amount} am {day} abgebucht.",
                   "{instrument}\nLastschrift\n-{amount} · {day}"],
    },
}


def stem(rng, home):
    if home == "zh":
        return "".join(rng.sample(ZH_STEM, 2))
    return ja_stem(rng) if home == "ja" else latin_stem(rng)


def price(rng, home, service):
    low, high = PRICES[home][service]
    whole = rng.randint(low, high)
    return whole // 10 * 10 if LOCALES[home]["zero_decimal"] else whole * 100 + rng.choice((0, 50, 99))


def make_bills(rng, home, merchants, cards, days, novel_share, split):
    taken = real_names({"home": LOCALES[home]}) | {merchant["name"].casefold() for merchant in merchants}
    bills = []
    for service in rng.sample(SERVICES, rng.randint(1, len(SERVICES))):
        invented = rng.random() < novel_share
        name = drawn(lambda: rng.choice(INVENTED[home][service]).format(stem=stem(rng, home)), split, taken) \
            if invented else rng.choice(PROVIDERS[home][service])
        taken.add(name.casefold())
        amount = price(rng, home, service)
        while amount in {bill["amount"] for bill in bills}:
            amount = price(rng, home, service)
        bills.append({
            "name": name, "service": service, "invented": invented, "amount": amount, "varies": service in VARYING,
            "dayOfMonth": rng.randint(1, 28), "reference": str(rng.randint(10 ** 8, 10 ** 10 - 1)),
            "card": rng.choice(cards),
            "fromDay": rng.randint(1, max(1, days - 1)) if rng.random() < LATER_START_SHARE else 0,
        })
    return bills


def due(user):
    start = date.fromisoformat(user["start"])
    return [(day, bill) for day in range(user["days"]) for bill in user["bills"]
            if day >= bill["fromDay"] and (start + timedelta(days=day)).day == bill["dayOfMonth"]]


def amount_due(rng, bill):
    return round(bill["amount"] * rng.uniform(*SWING)) if bill["varies"] else bill["amount"]


def notice_kind(rng, seen_before, amount_is_its_own):
    if rng.random() < EMAIL_SHARE:
        return "email"
    if not seen_before or rng.random() >= UNNAMED_SHARE:
        return "named"
    return rng.choice(UNNAMED) if amount_is_its_own else "reference"


def render(rng, home, loc, bill, amount, when, kind):
    printed = bill["name"].upper() if kind == "named" and rng.random() < 0.5 else bill["name"]
    content = rng.choice(TEMPLATES[home][kind]).format(
        merchant=printed, reference=bill["reference"], instrument=bill["card"], amount=loc["amount"](rng, amount),
        date=loc["date"](rng, when), day=loc["date_no_year"](when))
    if kind == "email":
        return content, {"mode": "none", "gold": "", "accepted": []}
    return content, {"mode": "exact", "gold": bill["card"], "accepted": [bill["card"]]}


def traits(bill, kind):
    return (["recurring_bill"] + (["date_without_year"] if kind != "email" else [])
            + ([f"{kind}_only"] if kind in UNNAMED else []) + (["invented_merchant"] if bill["invented"] else []))
