FROM mcr.microsoft.com/dotnet/sdk:10.0 AS build
WORKDIR /src
COPY stars.csproj .
RUN dotnet restore -r linux-x64
COPY Program.cs .
RUN dotnet publish -c Release -r linux-x64 --self-contained false --no-restore -o /app

FROM mcr.microsoft.com/dotnet/aspnet:10.0
WORKDIR /app
COPY --from=build /app .
USER $APP_UID
ENTRYPOINT ["dotnet", "stars.dll"]
