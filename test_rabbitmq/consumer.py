from rabbitmq import *
import asyncio

async def process_message(
    message: aio_pika.abc.AbstractIncomingMessage,
) -> None:
    """Обработчик сообщения, которое даставлено Consumer"""
    async with message.process():
        print(message.body)
        await asyncio.sleep(1)


async def main():
    """
    Запускаем потребителя RabbitMQ
    """
    connection = await connect_rabbitmq()
    channel = await connection.channel()

    # Задаёт предел в 100 доставленных, но ещё не подтверждённых сообщений для этого потребителя.
    await channel.set_qos(prefetch_count=100)

    # Обменник order типа direct
    exchange = await declare_orders_exchange(channel)
    
    # Объявляем очередь
    queue = await declare_notifications_queue(channel, exchange)

    # Ждем пока RabbitMQ подтвердит подписку
    await queue.consume(process_message)

    try:
        await asyncio.Future() # Бесконечно ждем
    finally:
        await connection.close() # Закрываем соединение

if __name__ == "__main__":
    asyncio.run(main())