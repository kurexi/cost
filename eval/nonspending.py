#!/usr/bin/env python3
import argparse
import json
import os
import random
from collections import Counter
from datetime import date

import make_suite
import receipts as v1
from real_receipts import HERE, write_suite
from suite import load_suite

KINDS = ("code", "refund", "received", "salary", "delivery", "reminder", "declined", "promo", "balance",
         "cancelled", "released", "price_drop", "travel")

PEOPLE = {
    "en-GB": ["Sam Patel", "Olivia Hughes", "James Walker", "Priya Shah", "Tom Evans", "Chloe Wright", "Aisha Khan"],
    "en-US": ["Alex Kim", "Jordan Lee", "Maria Garcia", "Chris Johnson", "Taylor Brooks", "Emily Chen", "Marcus Hill"],
    "zh": ["张伟", "王芳", "李娜", "刘洋", "陈静", "杨帆", "赵磊"],
    "ja": ["ヤマダ タロウ", "サトウ ハナコ", "スズキ ケンタ", "タナカ ユイ", "ワタナベ ショウ", "イトウ ミキ"],
    "fr": ["Camille Martin", "Lucas Bernard", "Léa Dubois", "Hugo Petit", "Manon Durand", "Julien Moreau"],
    "es": ["Laura Sánchez", "Pablo García", "Lucía Martín", "Javier López", "Carmen Ruiz", "Diego Fernández"],
    "de": ["Max Mustermann", "Anna Schmidt", "Lukas Weber", "Sophie Wagner", "Felix Becker", "Lena Hoffmann"],
}
APPS = {"en-GB": ["Monzo", "PayPal", "Revolut"], "en-US": ["Venmo", "Zelle", "Cash App", "PayPal"],
        "zh": ["微信支付", "支付宝"], "ja": ["PayPay", "LINE Pay"], "fr": ["Lydia", "PayPal", "Wero"],
        "es": ["Bizum", "PayPal"], "de": ["PayPal", "Wero"]}
BANKS = {"en-GB": ["Barclays", "HSBC", "Lloyds", "NatWest", "Monzo"],
         "en-US": ["Chase", "Bank of America", "Wells Fargo", "Citi"],
         "zh": ["招商银行", "工商银行", "建设银行", "中国银行"], "ja": ["三井住友銀行", "楽天銀行", "みずほ銀行", "ゆうちょ銀行"],
         "fr": ["BNP Paribas", "Crédit Agricole", "Société Générale", "Boursorama"],
         "es": ["BBVA", "Santander", "CaixaBank", "ING"], "de": ["Sparkasse", "Deutsche Bank", "Commerzbank", "ING"]}
COURIERS = {"en-GB": ["Royal Mail", "DPD", "Evri", "Amazon"], "en-US": ["UPS", "FedEx", "USPS", "Amazon"],
            "zh": ["顺丰速运", "京东物流", "中通快递", "圆通速递"], "ja": ["ヤマト運輸", "佐川急便", "日本郵便"],
            "fr": ["Colissimo", "Chronopost", "Mondial Relay", "DPD"], "es": ["Correos", "SEUR", "MRW", "GLS"],
            "de": ["DHL", "Hermes", "DPD", "GLS"]}
CITIES = {"en": ["Edinburgh", "Dublin", "Chicago", "Lisbon", "Rome"], "zh": ["上海", "成都", "广州", "西安"],
          "ja": ["札幌", "福岡", "大阪", "那覇"], "fr": ["Lyon", "Nice", "Bordeaux", "Lisbonne"],
          "es": ["Sevilla", "Bilbao", "Valencia", "Lisboa"], "de": ["Hamburg", "Wien", "Zürich", "Köln"]}
DAYS = {"en": ["today", "tomorrow", "on Monday", "on Thursday", "on Saturday"],
        "zh": ["今天", "明天", "后天", "周四", "周六"], "ja": ["本日", "明日", "明後日", "木曜日", "土曜日"],
        "fr": ["aujourd'hui", "demain", "lundi", "jeudi", "samedi"],
        "es": ["hoy", "mañana", "el lunes", "el jueves", "el sábado"],
        "de": ["heute", "morgen", "am Montag", "am Donnerstag", "am Samstag"]}
NOTES = {"en": ["dinner", "tickets", "rent", "petrol money", "birthday present", "taxi"],
         "zh": ["晚饭", "电影票", "房租", "车费", "生日礼物"], "ja": ["夕食代", "チケット代", "家賃", "立替分"],
         "fr": ["resto", "billets", "loyer", "cadeau", "essence"], "es": ["cena", "entradas", "alquiler", "regalo", "gasolina"],
         "de": ["Abendessen", "Tickets", "Miete Anteil", "Geschenk", "Tankgeld"]}
REMINDERS = {
    "en": ["Reminder: dentist appointment {day} at {time}.", "Team meeting moved to {time} {day}. Room 4B.",
           "Don't forget: parents' evening {day} at {time}.", "Call {person} back about the weekend plans.",
           "Yoga class {day} at {time} — bring your own mat."],
    "zh": ["提醒：{day}{time}看牙医。", "{day}{time}开会，记得带上季度报告。", "别忘了给{person}回电话。",
           "{day}{time}家长会，请准时参加。"],
    "ja": ["リマインダー：{day} {time}から歯医者の予約があります。", "{day}は{time}から定例ミーティングです。資料の準備をお願いします。",
           "{person}さんに折り返し電話する。", "{day} {time}から保護者会です。"],
    "fr": ["Rappel : rendez-vous chez le dentiste {day} à {time}.", "Réunion d'équipe déplacée à {time} {day}.",
           "Penser à rappeler {person} pour le week-end.", "Cours de yoga {day} à {time}."],
    "es": ["Recordatorio: cita con el dentista {day} a las {time}.", "Reunión de vecinos {day} a las {time} en el portal.",
           "Llamar a {person} para lo del fin de semana.", "Clase de yoga {day} a las {time}."],
    "de": ["Erinnerung: Zahnarzttermin {day} um {time}.", "Elternabend {day} um {time} Uhr.",
           "{person} wegen des Wochenendes zurückrufen.", "Teammeeting {day} auf {time} verschoben."],
}
TEMPLATES = {
    "en": {
        "code": ["Your one-time passcode is {code}. It expires in {minutes} minutes. Never share this code.",
                 "{bank}: {code} is your verification code. We will never call you to ask for it.",
                 "Use {code} to sign in to {merchant}. If this wasn't you, ignore this message."],
        "refund": ["Refund processed: {amount} has been returned to your card ending {last4}. It may take 3–5 days to appear.",
                   "{merchant} has issued a refund of {amount} to your original payment method.",
                   "Good news! Your return to {merchant} was accepted and {amount} is on its way back to you."],
        "received": ["You received {amount} from {person} — '{note}'", "{app}: {person} paid you {amount} for '{note}'.",
                     "{person} sent you {amount} via {app}."],
        "salary": ["{bank}: {amount} has been paid into your account ending {last4}. Ref: SALARY.",
                   "Deposit alert: {amount} credited to account ending {last4}."],
        "delivery": ["Your parcel from {merchant} will arrive {day} between {time} and {time2}.",
                     "{courier}: your package {tracking} is out for delivery {day}.",
                     "{courier} tried to deliver your parcel {tracking}. Rebook a delivery in the app."],
        "declined": ["{bank}: a payment of {amount} at {merchant} on your card ending {last4} was declined. You have not been charged.",
                     "Your card ending {last4} was declined for {amount} at {merchant}. Reply Y if this was you."],
        "promo": ["{merchant}: {percent}% off everything this weekend with code {promo}. Shop now!",
                  "Spend {amount} or more at {merchant} and get {amount2} off your next order. Ends {day}.",
                  "{merchant} sale: up to {percent}% off. Members get early access {day}."],
        "balance": ["{bank}: your available balance on account ending {last4} is {amount}.",
                    "Low balance alert: account ending {last4} has {amount} remaining."],
        "cancelled": ["Your order #{order} from {merchant} has been cancelled. You have not been charged.",
                      "{merchant}: we're sorry, order #{order} couldn't be fulfilled and was cancelled. Any payment will be released."],
        "released": ["{bank}: the pending authorisation of {amount} from {merchant} has been released.",
                     "The hold of {amount} placed by {merchant} on your card ending {last4} has expired and been released."],
        "price_drop": ["Price drop! An item on your wishlist at {merchant} is now {amount}.",
                       "{merchant}: the item you were watching is back in stock at {amount}."],
        "travel": ["Your driver {person} is arriving in {minutes} minutes.",
                   "Flight {flight} to {city}: gate {gate}, boarding at {time}.",
                   "Your train to {city} departs at {time} from platform {platform}."],
    },
    "zh": {
        "code": ["您的验证码为{code}，{minutes}分钟内有效，请勿泄露给他人。", "【{bank}】验证码：{code}。如非本人操作，请忽略本短信。",
                 "【{merchant}】您的登录验证码是{code}，请在{minutes}分钟内完成验证。"],
        "refund": ["退款成功：{amount}已原路退回至您的支付账户。", "【{merchant}】您的退款{amount}已到账，请注意查收。",
                   "您申请的售后退款已处理，{amount}将在1-3个工作日内退回尾号{last4}的银行卡。"],
        "received": ["【{bank}】您尾号{last4}的账户收到转账{amount}，付款方：{person}。", "{app}：{person}向你转账{amount}，备注：{note}。",
                     "{person}通过{app}向您转账{amount}，已存入零钱。"],
        "salary": ["【{bank}】您尾号{last4}的账户{day}入账工资{amount}。", "【{bank}】您的账户收入{amount}（代发工资），余额请登录手机银行查询。"],
        "delivery": ["【{courier}】您的快递已到达小区驿站，取件码{code}，请尽快领取。", "【{courier}】您的快件{tracking}正在派送中，预计{day}{time}前送达。",
                     "您在{merchant}购买的商品已发货，运单号{tracking}。"],
        "declined": ["【{bank}】您尾号{last4}的卡在{merchant}的{amount}交易失败，余额不足，未扣款。",
                     "支付失败：您在{merchant}的订单{amount}未支付成功，请重新支付。"],
        "promo": ["【{merchant}】全场{percent}折起，输入优惠码{promo}立享优惠！", "【{merchant}】满{amount}减{amount2}，活动{day}截止，快来抢购！"],
        "balance": ["【{bank}】您尾号{last4}的账户当前可用余额{amount}。", "【{bank}】余额提醒：您尾号{last4}的账户余额已低于{amount}。"],
        "cancelled": ["您在{merchant}的订单{order}已取消，未产生扣款。", "【{merchant}】很抱歉，您的订单{order}因库存不足已取消，款项将原路退回。"],
        "released": ["【{bank}】您尾号{last4}的卡在{merchant}的预授权{amount}已解除。"],
        "price_drop": ["降价提醒：您收藏的商品在{merchant}降至{amount}。", "【{merchant}】您关注的商品已到货，现价{amount}。"],
        "travel": ["您的网约车司机{person}将在{minutes}分钟后到达。", "航班{flight}飞往{city}，登机口{gate}，{time}开始登机。",
                   "您乘坐的前往{city}的列车{time}发车，请在{platform}号检票口候车。"],
    },
    "ja": {
        "code": ["認証コードは {code} です。{minutes}分間有効です。", "【{bank}】ワンタイムパスワード：{code}。第三者に教えないでください。",
                 "{merchant}のログイン確認コード：{code}"],
        "refund": ["【{merchant}】ご返金のお知らせ：{amount}をご返金いたしました。", "返金処理が完了しました。{amount}がカード（末尾{last4}）に返金されます。"],
        "received": ["【{bank}】振込入金のお知らせ：{amount} {person}様より", "{app}：{person}さんから{amount}を受け取りました。「{note}」",
                     "{person}さんから{app}で{amount}が送られました。"],
        "salary": ["【{bank}】給与振込のお知らせ：{amount}が口座（末尾{last4}）に入金されました。", "【{bank}】入金がありました：{amount}"],
        "delivery": ["【{courier}】お荷物のお届け予定：{day} {time}〜{time2}", "【{courier}】お荷物（伝票番号{tracking}）をお届けに伺いましたがご不在でした。",
                     "{merchant}でご注文の商品を発送しました。お問い合わせ番号：{tracking}"],
        "declined": ["【{bank}】カード（末尾{last4}）の{merchant}でのご利用{amount}は承認されませんでした。", "お支払いができませんでした：{merchant} {amount}。カード情報をご確認ください。"],
        "promo": ["【{merchant}】週末限定！全品{percent}%オフ。クーポンコード：{promo}", "【{merchant}】{amount}以上のお買い物で{amount2}引き。{day}まで。"],
        "balance": ["【{bank}】口座（末尾{last4}）の残高は{amount}です。", "【{bank}】残高が{amount}を下回りました。"],
        "cancelled": ["【{merchant}】ご注文（注文番号{order}）はキャンセルされました。料金は請求されません。"],
        "released": ["【{bank}】{merchant}の仮売上{amount}は取り消されました。"],
        "price_drop": ["値下げのお知らせ：お気に入りの商品が{merchant}で{amount}になりました。", "【{merchant}】入荷のお知らせ：お気に入りの商品が再入荷しました（{amount}）。"],
        "travel": ["ドライバーの{person}さんがあと{minutes}分で到着します。", "{flight}便 {city}行き：{gate}番搭乗口、{time}搭乗開始。",
                   "{city}行きの列車は{time}に{platform}番線から発車します。"],
    },
    "fr": {
        "code": ["Votre code de vérification est {code}. Il expire dans {minutes} minutes.", "{bank} : {code} est votre code de sécurité. Ne le communiquez à personne.",
                 "Code de connexion {merchant} : {code}"],
        "refund": ["Remboursement effectué : {amount} ont été recrédités sur votre carte se terminant par {last4}.", "{merchant} vous a remboursé {amount}. Le montant apparaîtra sous 3 à 5 jours."],
        "received": ["{app} : {person} vous a envoyé {amount} — « {note} ».", "Virement reçu : {amount} de {person} sur votre compte {bank}.",
                     "{person} vous a remboursé {amount} via {app}."],
        "salary": ["{bank} : virement reçu de {amount} (SALAIRE) sur votre compte se terminant par {last4}.", "{bank} : votre compte a été crédité de {amount}."],
        "delivery": ["Votre colis {courier} sera livré {day} entre {time} et {time2}.", "{courier} : votre colis {tracking} est disponible en point relais.",
                     "Votre commande {merchant} a été expédiée. Numéro de suivi : {tracking}."],
        "declined": ["{bank} : un paiement de {amount} chez {merchant} avec votre carte {last4} a été refusé. Aucun débit n'a eu lieu.",
                     "Paiement refusé : {amount} chez {merchant}. Vérifiez votre plafond de carte."],
        "promo": ["{merchant} : -{percent}% sur tout le site ce week-end avec le code {promo} !", "{merchant} : dès {amount} d'achat, {amount2} offerts. Jusqu'à {day}."],
        "balance": ["{bank} : le solde de votre compte se terminant par {last4} est de {amount}.", "{bank} : alerte solde bas, il vous reste {amount}."],
        "cancelled": ["Votre commande n°{order} chez {merchant} a été annulée. Vous n'avez pas été débité."],
        "released": ["{bank} : la pré-autorisation de {amount} de {merchant} a été levée."],
        "price_drop": ["Baisse de prix ! Un article de votre liste d'envies chez {merchant} est à {amount}.", "{merchant} : l'article que vous suivez est de retour en stock à {amount}."],
        "travel": ["Votre chauffeur {person} arrive dans {minutes} minutes.", "Vol {flight} pour {city} : porte {gate}, embarquement à {time}.",
                   "Votre train pour {city} part à {time}, voie {platform}."],
    },
    "es": {
        "code": ["Tu código de verificación es {code}. Caduca en {minutes} minutos.", "{bank}: {code} es tu clave de seguridad. No la compartas con nadie.",
                 "Código de acceso a {merchant}: {code}"],
        "refund": ["Reembolso realizado: te hemos devuelto {amount} en la tarjeta acabada en {last4}.", "{merchant} te ha devuelto {amount}. Lo verás en tu cuenta en 3-5 días."],
        "received": ["{app} recibido: {person} te ha enviado {amount} — '{note}'.", "Transferencia recibida: {amount} de {person} en tu cuenta {bank}.",
                     "{person} te ha pagado {amount} por {app}."],
        "salary": ["{bank}: has recibido una transferencia de {amount} (NÓMINA) en la cuenta acabada en {last4}.", "{bank}: ingreso de {amount} en tu cuenta."],
        "delivery": ["Tu pedido de {courier} llegará {day} entre las {time} y las {time2}.", "{courier}: tu envío {tracking} está en reparto.",
                     "Tu pedido de {merchant} ha sido enviado. Número de seguimiento: {tracking}."],
        "declined": ["{bank}: se ha denegado un pago de {amount} en {merchant} con tu tarjeta {last4}. No se ha cobrado nada.",
                     "Pago rechazado: {amount} en {merchant}. Revisa el límite de tu tarjeta."],
        "promo": ["{merchant}: {percent}% de descuento en todo este fin de semana con el código {promo}.", "{merchant}: por compras de más de {amount}, te regalamos {amount2}. Hasta {day}."],
        "balance": ["{bank}: el saldo disponible de tu cuenta acabada en {last4} es {amount}.", "{bank}: aviso de saldo bajo, te quedan {amount}."],
        "cancelled": ["Tu pedido n.º {order} de {merchant} ha sido cancelado. No se te ha cobrado nada."],
        "released": ["{bank}: se ha liberado la retención de {amount} de {merchant}."],
        "price_drop": ["¡Bajada de precio! Un artículo de tu lista de deseos en {merchant} está ahora a {amount}.", "{merchant}: el artículo que seguías vuelve a estar disponible a {amount}."],
        "travel": ["Tu conductor {person} llegará en {minutes} minutos.", "Vuelo {flight} a {city}: puerta {gate}, embarque a las {time}.",
                   "Tu tren a {city} sale a las {time} por la vía {platform}."],
    },
    "de": {
        "code": ["Ihr Bestätigungscode lautet {code}. Er ist {minutes} Minuten gültig.", "{bank}: Ihre TAN lautet {code}. Geben Sie sie niemals weiter.",
                 "Ihr Anmeldecode für {merchant}: {code}"],
        "refund": ["Erstattung: {amount} wurden auf Ihre Karte mit Endziffern {last4} zurückgebucht.", "{merchant} hat Ihnen {amount} erstattet. Die Gutschrift erscheint in 3–5 Tagen."],
        "received": ["Gutschrift: {amount} von {person} – '{note}'.", "{app}: {person} hat Ihnen {amount} gesendet.",
                     "Zahlungseingang auf Ihrem {bank}-Konto: {amount} von {person}."],
        "salary": ["{bank}: Gehaltseingang {amount} auf Ihrem Konto mit Endziffern {last4}.", "{bank}: Ihrem Konto wurden {amount} gutgeschrieben."],
        "delivery": ["Ihre {courier}-Sendung wird {day} zwischen {time} und {time2} Uhr zugestellt.", "{courier}: Ihr Paket {tracking} liegt in der Filiale zur Abholung bereit.",
                     "Ihre Bestellung bei {merchant} wurde versandt. Sendungsnummer: {tracking}."],
        "declined": ["{bank}: Eine Zahlung über {amount} bei {merchant} mit Ihrer Karte {last4} wurde abgelehnt. Es wurde nichts abgebucht.",
                     "Zahlung abgelehnt: {amount} bei {merchant}. Bitte prüfen Sie Ihr Kartenlimit."],
        "promo": ["{merchant}: {percent} % auf alles am Wochenende mit dem Code {promo}!", "{merchant}: Ab {amount} Einkaufswert {amount2} Rabatt. Nur bis {day}."],
        "balance": ["{bank}: Ihr verfügbarer Kontostand (Konto {last4}) beträgt {amount}.", "{bank}: Ihr Kontostand ist unter {amount} gefallen."],
        "cancelled": ["Ihre Bestellung Nr. {order} bei {merchant} wurde storniert. Es wurde nichts berechnet."],
        "released": ["{bank}: Die Vormerkung über {amount} von {merchant} wurde aufgehoben."],
        "price_drop": ["Preissenkung! Ein Artikel auf Ihrem Wunschzettel bei {merchant} kostet jetzt {amount}.", "{merchant}: Ihr beobachteter Artikel ist wieder verfügbar für {amount}."],
        "travel": ["Ihr Fahrer {person} ist in {minutes} Minuten da.", "Flug {flight} nach {city}: Gate {gate}, Boarding um {time}.",
                   "Ihr Zug nach {city} fährt um {time} von Gleis {platform}."],
    },
}


def clock(locale, hour, minute):
    if locale == "en-US":
        return f"{(hour - 1) % 12 + 1}:{minute:02d} {'AM' if hour < 12 else 'PM'}"
    return f"{hour}:{minute:02d}"


def money(rng, locale, low, high):
    minor = rng.randint(low, high)
    if v1.LOCALES[locale].get("zero_decimal"):
        minor = max(100, minor // 100 * 10)
    return v1.LOCALES[locale]["amount"](rng, minor)


def message(rng, user, kind):
    locale, language = user["home"], user["language"]
    merchants = sorted({r["merchant"] for r in user["records"] if r["merchant"]}) or ["Amazon"]
    hour, minute, length = rng.randint(8, 19), rng.choice((0, 15, 30, 45)), rng.choice((4, 6, 6, 8))
    slots = {
        "code": f"{rng.randint(0, 10 ** length - 1):0{length}d}", "time": clock(locale, hour, minute),
        "time2": clock(locale, hour + 2, 0),
        "minutes": rng.choice((3, 5, 10, 15, 30)), "last4": f"{rng.randint(0, 9999):04d}",
        "merchant": rng.choice(merchants), "person": rng.choice(PEOPLE[locale]), "app": rng.choice(APPS[locale]),
        "bank": rng.choice(BANKS[locale]), "courier": rng.choice(COURIERS[locale]), "note": rng.choice(NOTES[language]),
        "day": rng.choice(DAYS[language]), "city": rng.choice(CITIES[language]), "platform": rng.randint(1, 20),
        "tracking": f"{rng.choice(('JD', 'SF', 'H', '1Z', 'LX', ''))}{rng.randint(10 ** 9, 10 ** 11)}",
        "order": f"{rng.randint(10 ** 5, 10 ** 9)}", "percent": rng.choice((10, 15, 20, 25, 30, 40, 50)),
        "promo": rng.choice(("SAVE", "WEEKEND", "HELLO", "VIP", "FLASH")) + str(rng.choice((10, 15, 20, 25))),
        "flight": f"{rng.choice(('BA', 'UA', 'LH', 'AF', 'IB', 'NH', 'MU', 'FR'))} {rng.randint(100, 2999)}",
        "gate": f"{rng.choice('ABCDEF')}{rng.randint(1, 40)}" if rng.random() < 0.5 else str(rng.randint(1, 20)),
        "amount": money(rng, locale, 300, 250000), "amount2": money(rng, locale, 300, 3000),
    }
    if kind == "salary":
        slots["amount"] = money(rng, locale, 150000, 600000)
    if kind == "reminder":
        return rng.choice(REMINDERS[language]).format(**slots)
    return rng.choice(TEMPLATES[language][kind]).format(**slots)


def gold_for(user):
    return {"isSpending": False, "merchant": "", "merchantAccepted": [], "paymentInstrument": "",
            "paymentInstrumentMode": "none", "paymentInstrumentAccepted": [], "totalAmount": "",
            "amountMinorUnits": 0, "currencyCode": user["localCurrency"], "purchaseDate": "", "purchaseTime": "",
            "category": "", "proposedCategory": "", "proposalAccepted": [], "noteItems": [], "categoryAccepted": [],
            "tags": [], "proposedTagMode": "none"}


def frozen_contents(names):
    contents = set()
    for name in names:
        try:
            contents |= {case["content"] for case in load_suite(name)[1]}
        except SystemExit:
            continue
    return contents


def build(seed, users_per_locale, per_user, novel_share, frozen=frozenset()):
    ledger_cases, users = make_suite.build(seed, users_per_locale * 10, users_per_locale, novel_share=novel_share)
    days = {}
    for case in ledger_cases:
        days.setdefault(case["user"], []).append(case["today"])
    rng, cases, seen, stats = random.Random(f"nonspending-{seed}"), [], set(frozen), Counter()
    for user in users:
        for index in range(per_user):
            for _ in range(20):
                kind = KINDS[(index + rng.randrange(len(KINDS))) % len(KINDS)]
                content = " ".join(message(rng, user, kind).split())
                if content not in seen:
                    break
                stats["repeat_redrawn"] += 1
            else:
                raise SystemExit(f"{user['id']}: no new message after 20 tries")
            seen.add(content)
            stats[kind] += 1
            cases.append({"id": f"{user['id']}-n{index:03d}", "user": user["id"], "language": user["language"],
                          "homeLocale": user["home"], "style": "non_spending",
                          "traits": sorted({"non_spending", f"non_spending_{kind}"}),
                          "today": rng.choice(days.get(user["id"]) or [date(2026, 6, 1).isoformat()]),
                          "content": content, "expectedStatus": "not_spending", "gold": gold_for(user)})
    return make_suite.interleave(cases), users, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="train-nonspend")
    ap.add_argument("--seed", type=int, default=71)
    ap.add_argument("--users-per-locale", type=int, default=12)
    ap.add_argument("--per-user", type=int, default=8)
    ap.add_argument("--novel-share", type=float, default=0.5)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "suites"))
    args = ap.parse_args()
    from sft_data import FROZEN_SUITES
    cases, users, stats = build(args.seed, args.users_per_locale, args.per_user, args.novel_share,
                                frozen_contents(FROZEN_SUITES))
    meta = write_suite(os.path.join(args.out_dir, args.name), args.name, cases, users,
                       {"generator": "nonspending.py", "seed": args.seed, "usersPerLocale": args.users_per_locale,
                        "perUser": args.per_user, "novelShare": args.novel_share, "kinds": dict(sorted(stats.items()))})
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
