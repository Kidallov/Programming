import aio_pika
import json
from aio_pika.abc import AbstractChannel, AbstractQueue, AbstractExchange, ExchangeType
from config import *

# Создаем подключение к RabbitMQ
async def connect_rabbitmq():
    return await aio_pika.connect_robust("amqp://guest:guest@127.0.0.1:5672/")

# Объект обменника
async def declare_orders_exchange(channel: AbstractChannel):
    return await channel.declare_exchange(
        name=ORDER_EXCHANGE,
        type=ExchangeType.DIRECT,
        durable=True
    )

# Создаем очередь
async def declare_notifications_queue(
    channel: AbstractChannel,
    exchange: AbstractExchange | str
):
    dead_letter_exchange = await channel.declare_exchange(
        name=DEAD_LETTER_EXCHANGE,
        type=ExchangeType.DIRECT,
        durable=True,
    )
    dead_letter_queue = await channel.declare_queue(
        name=NOTIFICATIONS_DEAD_LETTER_QUEUE,
        durable=True,
    )
    
    # При пересылке RabbitMQ сохраняет исходный ключ маршрутизации
    await dead_letter_queue.bind(dead_letter_exchange, routing_key=ROUTING_KEY)

    queue: AbstractQueue = await channel.declare_queue(
        name=NOTIFICATIONS_QUEUE,
        durable=True,
        arguments={
            "x-message-ttl": 60_000,  # Срок ожидания доставки в миллисекундах
            "x-dead-letter-exchange": DEAD_LETTER_EXCHANGE, # Указывает в какой обменник переслать сообщение, если у него истёк срок жизни
            "x-max-length": 10_000,  # Максимум сообщений, ожидающих доставки
        }
    )
    
    # Направляет по ключу и возвращает очередь
    await queue.bind(exchange, routing_key=ROUTING_KEY)

    # возвращает Python-объект, через который программа может работать с очередью
    return queue


async def publish_json(exchange: AbstractExchange, routing_key: str, data: dict, persistent: bool = True):
    # Получаем bytes(json) 
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")

    delivery_mode = (
        aio_pika.DeliveryMode.PERSISTENT
        if persistent
        else aio_pika.DeliveryMode.NOT_PERSISTENT
    )

    # В памяти Python создаётся объект сообщения
    message = aio_pika.Message(
        body=body,
        content_type="application/json",
        content_encoding="utf-8",
        delivery_mode=delivery_mode
    )

    # Публикует подготовленное сообщение в обменник order с ключом "order.created"
    await exchange.publish(
        message=message,
        routing_key=routing_key,
    )
