from controllers import BaseHttpController

class HealthController(BaseHttpController):

    def register_routes(self):
        self.router.add_api_route(
            "",
            self.health,
            methods=["GET"]
        )

    async def health(self):
        return {
            "status": "healthy"
        }
    
health_router = HealthController().router